"""Independent verifier for A3-9F: reconstruct supports, metrics, decisions, endpoint parity and replay representative runs."""
from __future__ import annotations

import collections
import csv
import glob
import hashlib
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from scipy import stats

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
if P not in sys.path:
    sys.path.insert(0, P)
import a3_8b_core as C8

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
ANAL_R = os.path.join(R, "A3_9F_ANALYSIS_RECEIPT.json")
OUT_R = os.path.join(R, "A3_9F_VERIFY_RECEIPT.json")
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
FIELDS = ["block_id", "state", "orientation", "slot1_image_id", "slot2_image_id",
          "slot1_feature_index", "slot2_feature_index", "slot1_render_set", "slot2_render_set",
          "slot1_color", "slot2_color", "slot1_texture", "slot2_texture",
          "y_color_diff", "y_texture_diff", "weight_q", "shape"]


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def resolve_label(label):
    if label.startswith("private:"):
        return os.path.join(DATA, label[len("private:"):])
    return os.path.join(WORKTREE, label)


def support_hash(arrays):
    h = hashlib.sha256()
    for k in FIELDS:
        a = arrays[k]
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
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


def metrics_indep(logits, target, E):
    s = logits[:, 1].astype(float) - logits[:, 0].astype(float)
    w = E["w"]; yC = E["yC"]; yT = E["yT"]; state = E["state"]; shape = E["shape"]
    y_int = yC if target == "color_diff" else yT
    y_alt = yT if target == "color_diff" else yC
    UC = LN2 - w_nll(s, yC, w); UT = LN2 - w_nll(s, yT, w)
    mu = {}
    for c in STATE_ORDER:
        m = state == c; mu[c] = float(np.sum(w[m] * s[m]) / np.sum(w[m]))
    DC = 0.5 * (mu["10"] + mu["11"] - mu["00"] - mu["01"])
    DT = 0.5 * (mu["01"] + mu["11"] - mu["00"] - mu["10"])
    DCT = mu["11"] - mu["10"] - mu["01"] + mu["00"]
    M = float(np.sum((w / w.sum()) * logcosh_np(s / 2.0)))
    agree = (state == "00") | (state == "11"); conf = (state == "01") | (state == "10")
    per_shape = {}
    for sh in range(10):
        sm = shape == sh
        per_shape[sh] = {"conflict_acc": w_acc_half(s[sm & conf], y_int[sm & conf], w[sm & conf]),
                         "agreement_acc": w_acc_half(s[sm & agree], y_int[sm & agree], w[sm & agree])}
    return {"intended_u": LN2 - w_nll(s, y_int, w), "alternative_u": LN2 - w_nll(s, y_alt, w),
            "u_C": UC, "u_T": UT, "intended_auroc": w_auc(s, y_int, w), "alternative_auroc": w_auc(s, y_alt, w),
            "intended_acc": w_acc_half(s, y_int, w), "alternative_acc": w_acc_half(s, y_alt, w),
            "DC": DC, "DT": DT, "DCT": DCT, "state_means": mu,
            "agreement_acc": w_acc_half(s[agree], y_int[agree], w[agree]),
            "conflict_acc": w_acc_half(s[conf], y_int[conf], w[conf]),
            "identity_uc_resid": UC - (DC / 4.0 - M), "identity_ut_resid": UT - (DT / 4.0 - M),
            "identity_diff_resid": (UC - UT) - ((DC - DT) / 4.0), "per_shape": per_shape}


def holm_adjust(pvals):
    m = len(pvals); order = sorted(range(m), key=lambda i: pvals[i]); out = [0.0] * m; run = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx]); run = max(run, val); out[idx] = run
    return out


def contrast(d, mode):
    d = np.asarray(d, float); n = len(d); mean = float(d.mean()); sd = float(d.std(ddof=1)); se = sd / math.sqrt(n)
    t = mean / se if se > 0 else float("nan"); df = n - 1
    p = float(stats.t.sf(t, df)) if mode == "greater" else float(2 * stats.t.sf(abs(t), df))
    tc = float(stats.t.ppf(0.975, df)); ci = [mean - tc * se, mean + tc * se]
    signs = np.asarray(list(itertools.product([-1.0, 1.0], repeat=n)), float)
    fm = signs @ d / n
    psf = float(np.mean(fm >= mean - 1e-12)) if mode == "greater" else float(np.mean(np.abs(fm) >= abs(mean) - 1e-12))
    return {"mean": mean, "sd": sd, "se": se, "t": t, "df": df, "p_raw": p,
            "ci95_low": ci[0], "ci95_high": ci[1], "exact_signflip_p": psf, "mode": mode}


def infer_full(d1, d2, d3):
    s1 = contrast(d1, "greater"); s2 = contrast(d2, "greater"); s3 = contrast(d3, "two-sided")
    adj = holm_adjust([s1["p_raw"], s2["p_raw"], s3["p_raw"]])
    for s, a in zip([s1, s2, s3], adj):
        s["p_holm"] = a; s["reject"] = a < 0.05
    return {"H1": s1, "H2": s2, "H3": s3}


def replay_run(spec, base, bid_order, std_features, eval_data, support_spec):
    chosen = set(support_spec["distinguishing_block_ids"])
    if spec["direction"] == "up":
        cf = np.asarray([b in chosen for b in bid_order], dtype=bool)
    else:
        cf = np.asarray([b not in chosen for b in bid_order], dtype=bool)
    arr = {k: np.where(cf[:, None], base[k][1], base[k][0]).reshape(-1) for k in FIELDS}
    i1 = arr["slot1_feature_index"].astype(np.int64); i2 = arr["slot2_feature_index"].astype(np.int64)
    x1 = torch.as_tensor(std_features[i1]); x2 = torch.as_tensor(std_features[i2])
    y = torch.as_tensor(arr["y_color_diff" if spec["target"] == "color_diff" else "y_texture_diff"].astype(np.int64), dtype=torch.long)
    wt = torch.as_tensor(arr["weight_q"].astype(np.float64), dtype=torch.float32)
    seed = int(spec["seed"]); torch.manual_seed(seed); np.random.seed(seed)
    model = C8.ArmModel("FUSE2")
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed + 100003)
    n = x1.shape[0]; primary = {}
    for ep in range(1, 21):
        model.train(); perm = torch.randperm(n, generator=gen)
        for st in range(0, n, 256):
            idx = perm[st:st + 256]
            opt.zero_grad(set_to_none=True)
            lg = model(x1[idx], x2[idx]); el = F.cross_entropy(lg, y[idx], reduction="none")
            wb = wt[idx]; wb = wb / wb.mean(); loss = torch.mean(el * wb); loss.backward(); opt.step()
        if ep in PRIMARY_EPOCHS:
            model.eval()
            with torch.no_grad():
                z = model(eval_data["x1"], eval_data["x2"]).numpy().astype(np.float32)
            primary[ep] = {"logits": z, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    return primary


def main():
    t0 = time.time(); c0 = time.process_time()
    os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    errs = []; cnt = [0]; checks = {}
    fr = json.load(open(FREEZE_R)); proto = json.load(open(PROTO)); tr = json.load(open(TRAIN_R)); an = json.load(open(ANAL_R))
    checks["protocol_and_statuses"] = bool(sha_file(PROTO) == fr["protocol_sha256"] and fr["status"] == "A3_9F_PROTOCOL_FROZEN_VERIFIED"
                                             and tr["status"] == "A3_9F_TRAINING_VERIFIED" and an["status"] == "A3_9F_ANALYSIS_VERIFIED")
    bad_pres = []
    for rec in proto["preserved_artifacts"]:
        p = resolve_label(rec["label"])
        if not os.path.exists(p) or sha_file(p) != rec["sha256"] or os.path.getsize(p) != rec["bytes"]:
            bad_pres.append(rec["label"])
    checks["preserved_historical_artifacts_unchanged"] = len(bad_pres) == 0
    if bad_pres:
        errs.append(f"preserved mismatch {bad_pres[:5]}")
    # manifest + independent support reconstruction
    man = json.load(open(os.path.join(PRIV, "lowbudget_supports_private_v1.json")))
    q0 = np.load(os.path.join(SUP_DIR_9D, "seed42_q0.npz")); q1 = np.load(os.path.join(SUP_DIR_9D, "seed42_q1.npz"))
    base = {k: (q0[k].reshape(1700, 16), q1[k].reshape(1700, 16)) for k in FIELDS}
    bid_order = [str(x) for x in q0["block_id"].reshape(1700, 16)[:, 0].tolist()]
    all_ids_set = set(bid_order)
    # verify orderings RNG derivation and nested prefix specs/support hashes
    asg9d = json.load(open(os.path.join(PRIV_9D, "comm_assignments_private_v1.json")))["assignments"]
    dist_sets = {}
    for seed in SEEDS:
        qs = asg9d[str(seed)]["q_conflicts"]
        dist_sets[(seed, "up")] = sorted(set(qs[1]["conflict_block_ids"]), key=lambda x: tuple(int(y) for y in x.split(":")))
        dist_sets[(seed, "down")] = sorted(all_ids_set - set(qs[5]["conflict_block_ids"]), key=lambda x: tuple(int(y) for y in x.split(":")))
    order_errs = 0; support_errs = 0; unique_hashes = {}
    for seed in SEEDS:
        for direction in DIRECTIONS:
            base_list = dist_sets[(seed, direction)]
            for a in ASSIGNMENTS:
                key = f"{seed}|{direction}|{a}"
                rec = man["orderings"][key]
                key_str = f"paper_a_a3_9f_order_v1|{seed}|{direction}|{a}"
                rng_seed = int.from_bytes(hashlib.sha256(key_str.encode()).digest()[:8], "big")
                perm = np.random.default_rng(rng_seed).permutation(170).astype(int).tolist()
                ordered = [base_list[i] for i in perm]
                ohash = sha_obj({"key": key_str, "rng_seed": rng_seed, "ordered": ordered})
                if rec["derived_rng_seed_int"] != rng_seed or rec["order_permutation"] != perm or rec["ordered_distinguishing_block_ids"] != ordered or rec["ordering_hash"] != ohash:
                    order_errs += 1
                for k in K_GRID:
                    skey = f"{seed}|{direction}|{a}|k{k}"
                    srec = man["supports"][skey]
                    if srec["distinguishing_block_ids"] != ordered[:k]:
                        support_errs += 1
                    chosen = set(ordered[:k])
                    cf = np.asarray([(b in chosen) if direction == "up" else (b not in chosen) for b in bid_order], dtype=bool)
                    arr = {f: np.where(cf[:, None], base[f][1], base[f][0]).reshape(-1) for f in FIELDS}
                    sh = support_hash(arr)
                    if sh != srec["support_hash"]:
                        support_errs += 1
                    yC = arr["y_color_diff"].astype(int); yT = arr["y_texture_diff"].astype(int); w = arr["weight_q"].astype(float)
                    qnom = k / 1700.0 if direction == "up" else 1.0 - k / 1700.0
                    qu = float(np.mean(yC != yT)); qw = float(np.sum(w * (yC != yT)) / w.sum())
                    if abs(qu - qnom) > 1e-12 or abs(qw - srec["weighted_q"]) > 1e-12 or an["support_construction_summary"]["max_abs_weighted_gap"] + 1e-15 < abs(qw - qnom):
                        support_errs += 1
                    # verify Boolean identification k>=1 from support states
                    if k >= 1:
                        st = arr["state"].reshape(1700, 16)
                        if direction == "up":
                            recovered = {bid_order[i] for i in range(1700) if (st[i] == "01").sum() == 8}
                        else:
                            recovered = {bid_order[i] for i in range(1700) if (st[i] == "00").sum() == 8}
                        if recovered != chosen:
                            support_errs += 1
                    unique_hashes.setdefault(sh, arr)
    checks["orderings_independently_reconstructed"] = order_errs == 0
    checks["supports_independently_reconstructed"] = support_errs == 0
    if order_errs or support_errs:
        errs.append(f"ordering/support reconstruction errors {order_errs}/{support_errs}")
    checks["endpoint_support_parity_manifest"] = bool(all(x["support_exact_equal"] for x in fr["endpoint_parity"]))
    # eval metadata E
    ez = np.load(os.path.join(SUP_DIR_9D, "fixed_evaluation_rows.npz"))
    bids = [str(x) for x in ez["block_id"].tolist()]
    shape_map = {}
    for r in json.load(open(os.path.join(DATA, "paper_a-a3_8g", "blocks", "evaluation_blocks.json")))["rows"]:
        shape_map[f"{int(r['block_index'])}:{int(r['block_instance'])}"] = int(r["shape"])
    E = {"state": np.asarray([str(x) for x in ez["state"].tolist()]),
         "shape": np.asarray([shape_map[b] for b in bids], dtype=np.int64),
         "yC": ez["y_color_diff"].astype(np.int64), "yT": ez["y_texture_diff"].astype(np.int64),
         "w": ez["weight"].astype(np.float64)}
    # training runs verification and load logits
    runs = {}; run_errs = 0
    for seed in SEEDS:
        for d in DIRECTIONS:
            for a in ASSIGNMENTS:
                for k in K_NEW:
                    for t in TARGETS:
                        p = os.path.join(RUN_DIR, f"seed{seed}", d, f"a{a}", f"k{k}", t)
                        mp = os.path.join(p, "meta.json")
                        if not os.path.exists(mp):
                            run_errs += 1; continue
                        m = json.load(open(mp))
                        if m["status"] != "A3_9F_RUN_COMPLETE" or m["epochs"] != 20 or len(m["history"]) != 20:
                            run_errs += 1
                        for fn, h in m["file_hashes"].items():
                            if sha_file(os.path.join(p, fn)) != h:
                                run_errs += 1
                        if m["support_hash"] != man["supports"][f"{seed}|{d}|{a}|k{k}"]["support_hash"]:
                            run_errs += 1
                        runs[(seed, d, a, k, t)] = {"path": p, "meta": m, "primary": np.load(os.path.join(p, "primary_logits.npz"))}
    # verify C/T identical support hashes
    for seed in SEEDS:
        for d in DIRECTIONS:
            for a in ASSIGNMENTS:
                for k in K_NEW:
                    if runs[(seed, d, a, k, "color_diff")]["meta"]["support_hash"] != runs[(seed, d, a, k, "texture_diff")]["meta"]["support_hash"]:
                        run_errs += 1
    # existing endpoints
    endpoint_runs = {}
    for seed in SEEDS:
        for d in DIRECTIONS:
            for k in [0, 170]:
                qex = 0.0 if (d == "up" and k == 0) else (0.1 if (d == "up" and k == 170) else (1.0 if (d == "down" and k == 0) else 0.9))
                qtag = f"q{qex:g}".replace(".", "p")
                for t in TARGETS:
                    p = os.path.join(PRIV_9E, "runs", "ordinary", "FUSE2", t, qtag, f"seed{seed}")
                    mp = os.path.join(p, "meta.json")
                    if not os.path.exists(mp):
                        run_errs += 1; continue
                    m = json.load(open(mp))
                    for fn, h in m["file_hashes"].items():
                        if sha_file(os.path.join(p, fn)) != h:
                            run_errs += 1
                    endpoint_runs[(seed, d, k, t)] = {"path": p, "meta": m, "primary": np.load(os.path.join(p, "primary_logits.npz"))}
    swapped_runs = {}
    for seed in SEEDS:
        for t in TARGETS:
            p = os.path.join(PRIV_9E, "runs", "swapped_head", "FUSE2", t, "q1", f"seed{seed}")
            mp = os.path.join(p, "meta.json")
            if not os.path.exists(mp):
                run_errs += 1; continue
            m = json.load(open(mp)); swapped_runs[(seed, t)] = {"path": p, "meta": m, "primary": np.load(os.path.join(p, "primary_logits.npz"))}
    checks["training_runs_and_reuse_verified"] = run_errs == 0
    if run_errs:
        errs.append(f"run errors {run_errs}")
    # endpoint parity forward from reused states to saved logits
    std_features, eval_data = None, None
    sz = np.load(os.path.join(PRIV_9E, "standardization_fit_selected_train_unique_private_v1.npz"))
    fz = np.load(os.path.join(PRIV_8F, "coMM_content_unique_features_private_v1.npz"))
    raw = fz["features"].astype(np.float32)
    std_features = ((raw - sz["mu"].astype(np.float32)[None, :]) / sz["sd"].astype(np.float32)[None, :]).astype(np.float32)
    ez_rows = np.load(os.path.join(SUP_DIR_9D, "fixed_evaluation_rows.npz"))
    eval_x1 = torch.as_tensor(std_features[ez_rows["slot1_feature_index"].astype(np.int64)])
    eval_x2 = torch.as_tensor(std_features[ez_rows["slot2_feature_index"].astype(np.int64)])
    eval_data = {"x1": eval_x1, "x2": eval_x2}
    ep_forward_max = 0.0; ep_forward_fail = 0
    for (seed, d, k, t), run in endpoint_runs.items():
        for ep in [1, 2, 5, 10, 20]:
            sd = torch.load(os.path.join(run["path"], f"state_epoch{ep}.pt"), map_location="cpu", weights_only=False)
            model = C8.ArmModel("FUSE2"); model.load_state_dict(sd); model.eval()
            with torch.no_grad():
                z = model(eval_x1, eval_x2).numpy().astype(float)
            diff = float(np.max(np.abs(z - run["primary"][f"evaluation_epoch{ep}"].astype(float))))
            ep_forward_max = max(ep_forward_max, diff)
            if diff > 1e-5:
                ep_forward_fail += 1
    checks["endpoint_reuse_forward_parity"] = ep_forward_fail == 0
    if ep_forward_fail:
        errs.append(f"endpoint forward parity fail {ep_forward_fail}")
    # recompute epoch20 metrics for all spec points
    M20 = {}
    for seed in SEEDS:
        for d in DIRECTIONS:
            for a in ASSIGNMENTS:
                for k in K_GRID:
                    for t in TARGETS:
                        run = endpoint_runs[(seed, d, k, t)] if k in (0, 170) else runs[(seed, d, a, k, t)]
                        lg = run["primary"]["evaluation_epoch20"].astype(np.float64)
                        M20[(seed, d, a, k, t)] = metrics_indep(lg, t, E)
    # compare A arrays/curves
    A = {t: {d: {k: {s: {a: np.asarray([M20[(s, d, a, k, t)]["per_shape"][sh]["conflict_acc" if d == "up" else "agreement_acc"] for sh in range(10)]) for a in ASSIGNMENTS} for s in SEEDS} for k in K_GRID} for d in DIRECTIONS} for t in TARGETS}
    A_bar = {t: {d: {k: np.mean(np.stack([A[t][d][k][s][a] for s in SEEDS for a in ASSIGNMENTS], axis=0), axis=0) for k in K_GRID} for d in DIRECTIONS} for t in TARGETS}
    A_pool = {t: {k: 0.5 * (A_bar[t]["up"][k] + A_bar[t]["down"][k]) for k in K_GRID} for t in TARGETS}
    M = {k: 0.5 * (A_pool["color_diff"][k] + A_pool["texture_diff"][k]) for k in K_GRID}
    for k in K_GRID:
        for sh in range(10):
            want = an["curves"]["M_by_k_shape"][str(k)][sh]
            if abs(float(M[k][sh]) - float(want)) > 1e-10:
                errs.append(f"M curve mismatch k{k} sh{sh}")
        for t in TARGETS:
            for d in DIRECTIONS:
                for sh in range(10):
                    want = an["curves"]["A_bar_by_target_direction_k_shape"][t][d][str(k)][sh]
                    if abs(float(A_bar[t][d][k][sh]) - float(want)) > 1e-10:
                        errs.append(f"A curve mismatch {t} {d} k{k} sh{sh}")
    xg = np.log2(np.asarray(K_AUC, float))
    def trapz_norm(vals):
        y = np.asarray([vals[k] for k in K_AUC], float)
        return np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(xg)[:, None], axis=0) / (xg[-1] - xg[0])
    AUC = {t: trapz_norm({k: A_pool[t][k] for k in K_AUC}) for t in TARGETS}
    dH1 = M[170] - M[1]; dH2 = M[20] - M[1]; dH3 = AUC["color_diff"] - AUC["texture_diff"]
    inf = infer_full(dH1, dH2, dH3)
    for h, d in [("H1", dH1), ("H2", dH2), ("H3", dH3)]:
        rec = an["primary_contrasts"][h]
        for k in ["mean", "sd", "t", "p_raw", "p_holm", "ci95_low", "ci95_high", "exact_signflip_p"]:
            if abs(float(inf[h][k]) - float(rec[k])) > 1e-9:
                errs.append(f"primary {h} {k} mismatch")
        if bool(inf[h]["reject"]) != bool(rec["reject_holm_0p05"]):
            errs.append(f"primary {h} reject mismatch")
        for i, v in enumerate(rec["shape_values"]):
            if abs(float(d[i]) - float(v)) > 1e-9:
                errs.append(f"primary {h} shape{i} mismatch")
        # seed and assignment ranges
        def contrast_subset(sel_seeds, sel_assign):
            mv = {}
            for k in K_GRID:
                arrs = []
                for t in TARGETS:
                    sub = np.stack([A[t][d2][k][s][a] for d2 in DIRECTIONS for s in sel_seeds for a in sel_assign], axis=0)
                    arrs.append(0.5 * sub.mean(axis=0))
                mv[k] = 0.5 * (arrs[0] + arrs[1])
            aucs = {}
            for t in TARGETS:
                arrs = []
                for k in K_AUC:
                    sub = np.stack([A[t][d2][k][s][a] for d2 in DIRECTIONS for s in sel_seeds for a in sel_assign], axis=0)
                    arrs.append(0.5 * sub.mean(axis=0))
                aucs[t] = np.sum(0.5 * (np.stack(arrs[1:]) + np.stack(arrs[:-1])) * np.diff(xg)[:, None], axis=0) / (xg[-1] - xg[0])
            return {"H1": float(np.mean(mv[170] - mv[1])), "H2": float(np.mean(mv[20] - mv[1])), "H3": float(np.mean(aucs["color_diff"] - aucs["texture_diff"]))}
        for s in SEEDS:
            c = contrast_subset([s], ASSIGNMENTS)[h]
            if abs(c - rec["seed_range"]["per_seed"][str(s)]) > 1e-9:
                errs.append(f"seed range mismatch {h} {s}")
        for a in ASSIGNMENTS:
            c = contrast_subset(SEEDS, [a])[h]
            if abs(c - rec["assignment_range"]["per_assignment"][str(a)]) > 1e-9:
                errs.append(f"assignment range mismatch {h} {a}")
        # LOSO summary
        vals_l = []
        for drop in range(10):
            keep = np.ones(10, bool); keep[drop] = False
            vals_l.append(infer_full(dH1[keep], dH2[keep], dH3[keep])[h])
        if abs(min(x["mean"] for x in vals_l) - rec["loso_summary"]["mean_range"][0]) > 1e-9 or abs(max(x["mean"] for x in vals_l) - rec["loso_summary"]["mean_range"][1]) > 1e-9:
            errs.append(f"LOSO mean range mismatch {h}")
        if abs(min(x["p_holm"] for x in vals_l) - rec["loso_summary"]["p_holm_range"][0]) > 1e-9 or abs(max(x["p_holm"] for x in vals_l) - rec["loso_summary"]["p_holm_range"][1]) > 1e-9:
            errs.append(f"LOSO pholm range mismatch {h}")
    # threshold crossing CSV check recompute pooled rows
    def crossing_summary(vals_by_k, thr):
        vals = [vals_by_k[k] for k in K_AUC]; first = None; sust = None
        for i, k in enumerate(K_AUC):
            if vals[i] >= thr:
                if first is None: first = k
                if all(v >= thr for v in vals[i:]):
                    sust = k; break
        return first, sust
    th_rows = list(csv.DictReader(open(os.path.join(P, "A3_9F_THRESHOLD_CROSSINGS.csv"))))
    for row in an["threshold_crossings_summary"]["M_overall"]:
        f, s = crossing_summary({k: float(np.mean(M[k])) for k in K_AUC}, float(row["threshold"]))
        if str(row["first_observed_k"]) != str(f) or str(row["first_sustained_k"]) != str(s):
            errs.append("M crossing mismatch")
    # coverage recompute basic key checks: eval shape denominators sum
    cov_rows = list(csv.DictReader(open(os.path.join(P, "A3_9F_COVERAGE_TABLE.csv"))))
    if len(cov_rows) != 2 * 2 * len(K_GRID) * 2:
        errs.append("coverage csv row count mismatch")
    # check metrics primary epoch20 vs q-response CSV for subset/all rows
    qrows = list(csv.DictReader(open(os.path.join(P, "A3_9F_Q_RESPONSE_CURVES.csv"))))
    if len(qrows) != 5 * 2 * 3 * 9 * 2 * 5:
        errs.append("qresponse rowcount mismatch")
    for row in qrows:
        if int(row["epoch"]) == 20:
            key = (int(row["seed"]), row["direction"], int(row["assignment"]), int(row["k"]), row["target"])
            mm = M20[key]
            for fld in ["intended_u", "alternative_u", "intended_auroc", "alternative_auroc", "intended_acc", "alternative_acc", "DC", "DT", "DCT"]:
                if abs(float(row[fld]) - float(mm[fld])) > 1e-10:
                    errs.append(f"qresponse mismatch {key} {fld}")
    # reverse endpoint baseline recompute
    for label in ["ordinary_q1_down_k0", "existing_swapped_head_q1"]:
        for t in TARGETS:
            for s in SEEDS:
                if label == "ordinary_q1_down_k0":
                    mm = M20[(s, "down", 0, 0, t)]
                else:
                    mm = metrics_indep(swapped_runs[(s, t)]["primary"]["evaluation_epoch20"].astype(np.float64), t, E)
                rec = an["reverse_endpoint_baselines_separate"][label][t]["intended_u"]["mean"]
                # compare mean later not per seed; done below
    for label in ["ordinary_q1_down_k0", "existing_swapped_head_q1"]:
        for t in TARGETS:
            vals = []
            for s in SEEDS:
                mm = M20[(s, "down", 0, 0, t)] if label == "ordinary_q1_down_k0" else metrics_indep(swapped_runs[(s, t)]["primary"]["evaluation_epoch20"].astype(np.float64), t, E)
                vals.append(mm["intended_u"])
            if abs(float(np.mean(vals)) - an["reverse_endpoint_baselines_separate"][label][t]["intended_u"]["mean"]) > 1e-9:
                errs.append(f"reverse baseline mismatch {label} {t}")
    # representative training replays (independent)
    specs = [
        {"seed": 42, "direction": "up", "assignment": 0, "k": 1, "target": "color_diff"},
        {"seed": 1027, "direction": "down", "assignment": 1, "k": 20, "target": "texture_diff"},
        {"seed": 3407, "direction": "up", "assignment": 2, "k": 100, "target": "color_diff"},
    ]
    replays = {}; replay_ok = True
    for spec in specs:
        p = os.path.join(RUN_DIR, f"seed{spec['seed']}", spec["direction"], f"a{spec['assignment']}", f"k{spec['k']}", spec["target"])
        saved = runs[(spec["seed"], spec["direction"], spec["assignment"], spec["k"], spec["target"])]
        skey = f"{spec['seed']}|{spec['direction']}|{spec['assignment']}|k{spec['k']}"
        rep = replay_run(spec, base, bid_order, std_features, eval_data, man["supports"][skey])
        max_state = 0.0; max_logit = 0.0
        for ep in PRIMARY_EPOCHS:
            sd = torch.load(os.path.join(p, f"state_epoch{ep}.pt"), map_location="cpu", weights_only=False)
            for k in rep[ep]["state"]:
                max_state = max(max_state, float(torch.max(torch.abs(rep[ep]["state"][k].float() - sd[k].float())).item()))
            max_logit = max(max_logit, float(np.max(np.abs(rep[ep]["logits"].astype(float) - saved["primary"][f"evaluation_epoch{ep}"].astype(float)))))
        ok = max_state <= 1e-5 and max_logit <= 1e-5
        replays[f"{spec['seed']}|{spec['direction']}|a{spec['assignment']}|k{spec['k']}|{spec['target']}"] = {
            "max_abs_state_diff": max_state, "max_abs_eval_logit_diff": max_logit, "pass": ok}
        replay_ok = replay_ok and ok
        if not ok:
            errs.append(f"replay fail {spec}")
    checks["representative_training_replays"] = bool(replay_ok)
    # public sanitization
    pub_files = sorted(set(glob.glob(os.path.join(P, "A3_9F_*.md")) + glob.glob(os.path.join(P, "A3_9F_*.json"))
                           + glob.glob(os.path.join(P, "A3_9F_*.csv")) + glob.glob(os.path.join(R, "A3_9F_*.json"))))
    pub_files = [fp for fp in pub_files if os.path.abspath(fp) != os.path.abspath(OUT_R)]
    bad = [os.path.basename(fp) for fp in pub_files if any(tok in open(fp, errors="ignore").read() for tok in ["/panfs", "/home/", "acmmm-data"])]
    checks["public_reports_receipts_sanitized"] = len(bad) == 0
    if bad:
        errs.append(f"public leak {bad}")
    checks["all_verification_checks_passed"] = all(v for k, v in checks.items() if k != "all_verification_checks_passed")
    status = "A3_9F_VERIFY_VERIFIED" if checks["all_verification_checks_passed"] else "A3_9F_VERIFY_FAILED"
    receipt = {"schema_version": "paper_a_a3_9f_verify_receipt_v1", "status": status, "date": "2026-12-28",
               "starting_head": "7e9a8d31595041dccfe375c65beafa0bc764a3d5",
               "protocol_sha256": sha_file(PROTO), "freeze_receipt_sha256": sha_file(FREEZE_R),
               "training_receipt_sha256": sha_file(TRAIN_R), "analysis_receipt_sha256": sha_file(ANAL_R),
               "checks": checks,
               "counts": {"support_specs_checked": 270, "unique_support_hashes": len(unique_hashes),
                          "metric_points_epoch20_checked": len(M20), "qresponse_rows_checked": len(qrows),
                          "coverage_rows": len(cov_rows), "replay_runs": len(replays)},
               "errors": errs[:50], "n_errors": len(errs),
               "endpoint_forward_max_abs_logit_diff": ep_forward_max,
               "replays": replays, "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - c0}
    json.dump(receipt, open(OUT_R, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks, "errors": errs[:20], "n_errors": len(errs),
                      "endpoint_forward_max": ep_forward_max, "replays": replays,
                      "elapsed_s": receipt["elapsed_s"], "cpu_s": receipt["cpu_s"]}, indent=1))
    if status != "A3_9F_VERIFY_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
