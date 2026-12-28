"""Independent verifier for A3-9E: reconstruct metrics/inference/controls and replay representative runs."""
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
from scipy.optimize import minimize_scalar

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
if P not in sys.path:
    sys.path.insert(0, P)
import a3_8b_core as C8

R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_9D = os.path.join(DATA, "paper_a-a3_9d")
PRIV_8F = os.path.join(DATA, "paper_a-a3_8f")
PRIV = os.path.join(DATA, "paper_a-a3_9e")
SUP_DIR = os.path.join(PRIV_9D, "comm_supports_private")
RUN_DIR = os.path.join(PRIV, "runs")
PROTO = os.path.join(P, "A3_9E_FROZEN_PROTOCOL.json")
FREEZE_R = os.path.join(R, "A3_9E_FREEZE_RECEIPT.json")
TRAIN_R = os.path.join(R, "A3_9E_TRAINING_RECEIPT.json")
ANAL_R = os.path.join(R, "A3_9E_ANALYSIS_RECEIPT.json")
OUT_R = os.path.join(R, "A3_9E_VERIFY_RECEIPT.json")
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


def resolve_label(label):
    if label.startswith("private:"):
        return os.path.join(DATA, label[len("private:"):])
    return os.path.join(WORKTREE, label)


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
    if len(ss) == 0:
        return float("nan")
    starts = np.r_[0, np.where(ss[1:] != ss[:-1])[0] + 1]
    gn = np.add.reduceat(ww * (1 - yy), starts)
    gp = np.add.reduceat(ww * yy, starts)
    before = np.r_[0.0, np.cumsum(gn)[:-1]]
    Wp = float((ww * yy).sum()); Wn = float((ww * (1 - yy)).sum())
    if Wp <= 0 or Wn <= 0:
        return float("nan")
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
    st = {}
    for code in STATE_ORDER:
        m = state == code; ws = w[m]; ss = s[m]
        st[code] = {"mean_s": float(np.sum(ws * ss) / ws.sum()),
                    "acc_intended": w_acc_half(ss, y_int[m], ws),
                    "u_intended": LN2 - w_nll(ss, y_int[m], ws)}
    mu = {c: st[c]["mean_s"] for c in STATE_ORDER}
    DC = 0.5 * (mu["10"] + mu["11"] - mu["00"] - mu["01"])
    DT = 0.5 * (mu["01"] + mu["11"] - mu["00"] - mu["10"])
    DCT = mu["11"] - mu["10"] - mu["01"] + mu["00"]
    wnorm = w / w.sum(); M = float(np.sum(wnorm * logcosh_np(s / 2.0)))
    agree = (state == "00") | (state == "11"); conf = (state == "01") | (state == "10")
    ag_acc = w_acc_half(s[agree], y_int[agree], w[agree])
    cf_acc = w_acc_half(s[conf], y_int[conf], w[conf])
    per_shape = {}
    for sh in range(10):
        sm = shape == sh
        per_shape[sh] = {"agreement_acc": w_acc_half(s[sm & agree], y_int[sm & agree], w[sm & agree]),
                         "conflict_acc": w_acc_half(s[sm & conf], y_int[sm & conf], w[sm & conf])}
    return {"intended_u": LN2 - w_nll(s, y_int, w), "alternative_u": LN2 - w_nll(s, y_alt, w),
            "u_C": UC, "u_T": UT, "intended_auroc": w_auc(s, y_int, w), "alternative_auroc": w_auc(s, y_alt, w),
            "intended_acc": w_acc_half(s, y_int, w), "alternative_acc": w_acc_half(s, y_alt, w),
            "DC": DC, "DT": DT, "DCT": DCT, "mean_logcosh": M, "state_means": mu, "states": st,
            "agreement_acc": ag_acc, "conflict_acc": cf_acc,
            "identity_uc_resid": UC - (DC / 4.0 - M), "identity_ut_resid": UT - (DT / 4.0 - M),
            "identity_diff_resid": (UC - UT) - ((DC - DT) / 4.0), "per_shape": per_shape}


def holm(p):
    m = len(p); order = sorted(range(m), key=lambda i: p[i]); out = [0.0] * m; run = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx]); run = max(run, val); out[idx] = run
    return out


def contrast(d, kind):
    d = np.asarray(d, float); n = len(d); mean = float(d.mean()); sd = float(d.std(ddof=1)); se = sd / math.sqrt(n)
    t = mean / se if se > 0 else float("nan"); df = n - 1
    p = float(stats.t.sf(t, df)) if kind == "greater" else float(2 * stats.t.sf(abs(t), df))
    tc = float(stats.t.ppf(0.975, df))
    signs = np.asarray(list(itertools.product([-1.0, 1.0], repeat=n)), float)
    fm = signs @ d / n
    psf = float(np.mean(fm >= mean - 1e-12)) if kind == "greater" else float(np.mean(np.abs(fm) >= abs(mean) - 1e-12))
    return {"mean": mean, "sd": sd, "se": se, "t": t, "df": df, "p_raw": p,
            "ci95": [mean - tc * se, mean + tc * se],
            "ci95_low": mean - tc * se, "ci95_high": mean + tc * se,
            "exact_signflip_p": psf, "alternative": kind}


def compare_num(label, got, want, tol, errs, cnt):
    cnt[0] += 1
    if isinstance(want, bool) or isinstance(got, bool):
        if bool(got) != bool(want):
            errs.append(f"{label}: {got} != {want}")
        return
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        if not (math.isfinite(float(got)) and math.isfinite(float(want))) or abs(float(got) - float(want)) > tol:
            errs.append(f"{label}: {got} vs {want}")
        return
    if got != want:
        errs.append(f"{label}: {got} != {want}")


def load_std_and_roles():
    fr = json.load(open(FREEZE_R)); proto = json.load(open(PROTO))
    assert sha_file(PROTO) == fr["protocol_sha256"]
    fz = np.load(os.path.join(PRIV_8F, "coMM_content_unique_features_private_v1.npz"))
    raw = fz["features"].astype(np.float32)
    # independent standardization from inventory block definitions
    blocks_m = json.load(open(os.path.join(PRIV_9D, "comm_blocks_private_v1.json")))
    idxs = sorted({int(im["feature_index"]) for b in blocks_m["inventory"]["blocks"] for im in b["images"]})
    xf = raw[np.asarray(idxs, dtype=np.int64)]
    mu = xf.mean(axis=0).astype(np.float32)
    sd = np.maximum(xf.std(axis=0, ddof=0).astype(np.float32), np.float32(1e-6))
    sz = np.load(os.path.join(PRIV, "standardization_fit_selected_train_unique_private_v1.npz"))
    std_err = max(float(np.max(np.abs(sz["mu"] - mu))), float(np.max(np.abs(sz["sd"] - sd))))
    assert len(idxs) == 13600 and std_err <= 1e-6
    std_features = ((raw - mu[None, :]) / sd[None, :]).astype(np.float32)
    roles = {}
    for role in ["selection", "calibration", "evaluation"]:
        rz = np.load(os.path.join(SUP_DIR, f"fixed_{role}_rows.npz"))
        i1 = rz["slot1_feature_index"].astype(np.int64); i2 = rz["slot2_feature_index"].astype(np.int64)
        roles[role] = {
            "x1": torch.as_tensor(std_features[i1]), "x2": torch.as_tensor(std_features[i2]),
            "yC": rz["y_color_diff"].astype(np.int64), "yT": rz["y_texture_diff"].astype(np.int64),
            "w": rz["weight"].astype(np.float64), "block_id": [str(x) for x in rz["block_id"].tolist()],
            "state": np.asarray([str(x) for x in rz["state"].tolist()]),
            "shape_feat_idx": None,
        }
    return fr, proto, std_features, roles, std_err


def weights_sel(s, y, w):
    w = np.asarray(w, float); w = w / w.sum()
    el = np.logaddexp(0.0, np.asarray(s, float)) - np.asarray(y, float) * np.asarray(s, float)
    pred = (np.asarray(s) >= 0).astype(float)
    return float(np.sum(w * el)), float(np.sum(w * (pred == y)))


def fit_temp(s, y, w):
    s = np.asarray(s, float); y = np.asarray(y, float); w = np.asarray(w, float); w = w / w.sum()
    def obj(lt):
        T = math.exp(float(lt)); p = 1.0 / (1.0 + np.exp(-s / T)); pc = np.clip(p, 1e-12, 1 - 1e-12)
        return float(np.sum(w * (-(y * np.log(pc) + (1 - y) * np.log(1 - pc)))))
    res = minimize_scalar(obj, bounds=(-2.0, 3.0), method="bounded", options={"xatol": 1e-10})
    return float(math.exp(float(res.x))), float(res.x), bool(res.success)


def replay_run(spec, std_features, roles):
    seed = spec["seed"]; target = spec["target"]; arm = spec["arm"]; q = spec["q"]; variant = spec["variant"]
    z = np.load(os.path.join(SUP_DIR, f"seed{seed}_{qtag(q)}.npz"))
    i1 = z["slot1_feature_index"].astype(np.int64); i2 = z["slot2_feature_index"].astype(np.int64)
    x1 = torch.as_tensor(std_features[i1]); x2 = torch.as_tensor(std_features[i2])
    y = torch.as_tensor((z["y_color_diff"] if target == "color_diff" else z["y_texture_diff"]).astype(np.int64), dtype=torch.long)
    wt = torch.as_tensor(z["weight_q"].astype(np.float64), dtype=torch.float32)
    torch.manual_seed(seed); np.random.seed(seed)
    model = C8.ArmModel(arm)
    if variant == "swapped_head":
        with torch.no_grad():
            w0 = model.head.weight.clone(); b0 = model.head.bias.clone()
            model.head.weight.copy_(w0.flip(0)); model.head.bias.copy_(b0.flip(0))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed + 100003)
    sel = roles["selection"]; cal = roles["calibration"]; ev = roles["evaluation"]
    ysel = sel["yC"] if target == "color_diff" else sel["yT"]
    ycal = cal["yC"] if target == "color_diff" else cal["yT"]
    best_val = float("inf"); best_epoch = 0; best_state = None; bad = 0; history = []
    primary = {}
    n = x1.shape[0]
    for ep in range(1, 101):
        model.train(); perm = torch.randperm(n, generator=gen); ep_loss = 0.0; seen = 0
        for st in range(0, n, 256):
            idx = perm[st:st + 256]
            opt.zero_grad(set_to_none=True)
            lg = model(x1[idx], x2[idx])
            el = F.cross_entropy(lg, y[idx], reduction="none")
            wb = wt[idx]; wb = wb / wb.mean()
            loss = torch.mean(el * wb); loss.backward(); opt.step()
            ep_loss += float(loss.item()) * int(idx.numel()); seen += int(idx.numel())
        model.eval()
        with torch.no_grad():
            zsel = model(sel["x1"], sel["x2"])
            s = (zsel[:, 1] - zsel[:, 0]).numpy().astype(float)
            vn, va = weights_sel(s, ysel, sel["w"])
        history.append({"epoch": ep, "train_loss": ep_loss / max(1, seen), "val_sel_nll": vn, "val_sel_acc": va})
        if ep in PRIMARY_EPOCHS:
            with torch.no_grad():
                lge = model(ev["x1"], ev["x2"]).numpy().astype(np.float32)
            primary[ep] = {"logits": lge, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        if vn < best_val - 1e-6:
            best_val = vn; best_epoch = ep; bad = 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 20:
                break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        sec_eval = model(ev["x1"], ev["x2"]).numpy().astype(np.float32)
        zcal = model(cal["x1"], cal["x2"]).numpy().astype(np.float32)
    s_cal = zcal[:, 1].astype(float) - zcal[:, 0].astype(float)
    T, logT, ok = fit_temp(s_cal, ycal, cal["w"])
    return {"primary": primary, "n_epochs_run": len(history), "selected_epoch": best_epoch,
            "selected_val_nll": best_val, "history": history, "sec_eval": sec_eval,
            "temperature": T, "temperature_fit": {"T": T, "logT": logT, "success": ok}}


def main():
    t0 = time.time(); c0 = time.process_time()
    os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    errs = []; cnt = [0]; checks = {}
    fr = json.load(open(FREEZE_R)); proto = json.load(open(PROTO)); train_r = json.load(open(TRAIN_R)); an = json.load(open(ANAL_R))
    checks["protocol_and_receipt_statuses"] = bool(
        sha_file(PROTO) == fr["protocol_sha256"] and fr["status"] == "A3_9E_PROTOCOL_FROZEN_VERIFIED"
        and train_r["status"] == "A3_9E_TRAINING_VERIFIED" and an["status"] == "A3_9E_ANALYSIS_VERIFIED")
    # preserved hashes
    bad_pres = []
    for rec in fr["preserved_artifacts"]:
        p = resolve_label(rec["label"])
        if not os.path.exists(p) or sha_file(p) != rec["sha256"] or os.path.getsize(p) != rec["bytes"]:
            bad_pres.append(rec["label"])
    checks["preserved_historical_artifacts_unchanged"] = len(bad_pres) == 0
    if bad_pres:
        errs.append(f"preserved mismatch {bad_pres[:5]}")
    fr2, proto2, std_features, roles, std_err = load_std_and_roles()
    checks["standardization_recomputed"] = bool(std_err <= 1e-6)
    if std_err > 1e-6:
        errs.append(f"std err {std_err}")
    # eval metadata E
    ev = roles["evaluation"]
    shape_map = {}
    for r in json.load(open(os.path.join(DATA, "paper_a-a3_8g", "blocks", "evaluation_blocks.json")))["rows"]:
        shape_map[f"{int(r['block_index'])}:{int(r['block_instance'])}"] = int(r["shape"])
    E = {"w": ev["w"], "yC": ev["yC"], "yT": ev["yT"], "state": ev["state"],
         "shape": np.asarray([shape_map[b] for b in ev["block_id"]], dtype=np.int64)}
    # Load all runs and verify files/hashes/forward consistency
    runs = {}; forward_max = 0.0; forward_fail = 0
    for variant, arm, target, q, seed in ([("ordinary", a, t, q, s) for a in ARMS for t in TARGETS for q in Q_GRID for s in SEEDS]
                                           + [("swapped_head", "FUSE2", t, 1.0, s) for t in TARGETS for s in SEEDS]):
        p = run_path(variant, arm, target, q, seed)
        m = json.load(open(os.path.join(p, "meta.json")))
        for fn, h in m["file_hashes"].items():
            if sha_file(os.path.join(p, fn)) != h:
                errs.append(f"run hash {variant}/{arm}/{target}/q{q}/seed{seed}/{fn}")
        prim = np.load(os.path.join(p, "primary_logits.npz"))
        sec = np.load(os.path.join(p, "secondary_logits.npz"))
        # verify history/selection stopping logic
        hist = m["history"]
        hist_ok = len(hist) == m["n_epochs_run"] and 20 <= len(hist) <= 100
        bv = float("inf"); be = 0; bad = 0
        for item in hist:
            if item["val_sel_nll"] < bv - 1e-6:
                bv = item["val_sel_nll"]; be = item["epoch"]; bad = 0
            else:
                bad += 1
                if bad >= 20 and item["epoch"] != len(hist):
                    hist_ok = False
        if not (hist_ok and be == m["selected_epoch"] and abs(bv - m["selected_val_nll"]) < 1e-12):
            errs.append(f"history/selection logic {p}")
        runs[(variant, arm, target, q, seed)] = {"path": p, "meta": m, "primary": prim, "secondary": sec}
    # forward checks using independent standardized features
    ev_x1 = roles["evaluation"]["x1"]; ev_x2 = roles["evaluation"]["x2"]
    for key, run in runs.items():
        variant, arm, target, q, seed = key
        for ep in PRIMARY_EPOCHS:
            sd = torch.load(os.path.join(run["path"], f"state_epoch{ep}.pt"), map_location="cpu", weights_only=False)
            model = C8.ArmModel(arm); model.load_state_dict(sd); model.eval()
            with torch.no_grad():
                z = model(ev_x1, ev_x2).numpy().astype(np.float64)
            d = float(np.max(np.abs(z - run["primary"][f"evaluation_epoch{ep}"].astype(np.float64))))
            forward_max = max(forward_max, d)
            if d > 1e-5:
                forward_fail += 1
        sd = torch.load(os.path.join(run["path"], "state_secondary.pt"), map_location="cpu", weights_only=False)
        model = C8.ArmModel(arm); model.load_state_dict(sd); model.eval()
        with torch.no_grad():
            z = model(ev_x1, ev_x2).numpy().astype(np.float64)
        d = float(np.max(np.abs(z - run["secondary"]["evaluation"].astype(np.float64))))
        forward_max = max(forward_max, d)
        if d > 1e-5:
            forward_fail += 1
    # verify temperatures from saved secondary calibration logits against meta
    temp_err = 0.0; temp_fail = 0
    cal_ev = roles["calibration"]
    for key, run in runs.items():
        variant, arm, target, q, seed = key
        zcal = run["secondary"]["calibration"].astype(np.float64)
        s_cal = zcal[:, 1] - zcal[:, 0]
        y_cal = cal_ev["yC"] if target == "color_diff" else cal_ev["yT"]
        T, logT, ok = fit_temp(s_cal, y_cal, cal_ev["w"])
        dT = abs(T - float(run["meta"]["temperature"]))
        temp_err = max(temp_err, dT)
        if dT > 1e-6:
            temp_fail += 1
    checks["temperature_recomputed_from_saved_logits"] = bool(temp_fail == 0)
    checks["temperature_max_abs_diff_le_1e6"] = bool(temp_err <= 1e-6)
    if temp_fail:
        errs.append(f"temperature recompute fail {temp_fail} max {temp_err}")
    checks["saved_states_forward_logits_consistent"] = bool(forward_fail == 0)
    checks["forward_max_abs_logit_diff_le_1e5"] = bool(forward_max <= 1e-5)
    if forward_fail:
        errs.append(f"forward failures {forward_fail} max {forward_max}")
    # recompute metrics primary all runs/epochs
    metrics = {}
    max_id = {"uc": 0.0, "ut": 0.0, "diff": 0.0}
    for key, run in runs.items():
        variant, arm, target, q, seed = key
        metrics[key] = {}
        for ep in PRIMARY_EPOCHS:
            m = metrics_indep(run["primary"][f"evaluation_epoch{ep}"], target, E)
            metrics[key][ep] = m
            max_id["uc"] = max(max_id["uc"], abs(m["identity_uc_resid"]))
            max_id["ut"] = max(max_id["ut"], abs(m["identity_ut_resid"]))
            max_id["diff"] = max(max_id["diff"], abs(m["identity_diff_resid"]))
    checks["identity_recomputed"] = bool(max(max_id.values()) <= 1e-8)
    if max(max_id.values()) > 1e-8:
        errs.append(f"identity max {max_id}")
    # compare primary summary receipt
    tol = 1e-10
    ps = an["primary_summary_epoch20"]
    for arm in ARMS:
        for target in TARGETS:
            for q in Q_GRID:
                label = f"{arm}_{target}_q{q:g}"
                rec = ps[label]
                mlist = [metrics[("ordinary", arm, target, q, seed)][20] for seed in SEEDS]
                for field in ["intended_u", "alternative_u", "intended_auroc", "alternative_auroc", "intended_acc",
                              "alternative_acc", "DC", "DT", "DCT", "agreement_acc", "conflict_acc"]:
                    vals = [x[field] for x in mlist]
                    compare_num(f"summary_{label}_{field}_mean", float(np.mean(vals)), rec[field]["mean"], tol, errs, cnt)
                    compare_num(f"summary_{label}_{field}_std", float(np.std(vals, ddof=1)), rec[field]["std"], tol, errs, cnt)
    # compare CSV hash
    csvp = os.path.join(P, "A3_9E_Q_RESPONSE_TABLES.csv")
    checks["q_response_csv_hash"] = sha_file(csvp) == an["csv_files"]["q_response_csv_sha256"]
    if not checks["q_response_csv_hash"]:
        errs.append("qresponse csv hash mismatch")
    # recompute distinguishing accuracy and primary contrasts
    A = {t: {q: {s: np.zeros(10) for s in SEEDS} for q in Q_GRID} for t in TARGETS}
    for t in TARGETS:
        for q in Q_GRID:
            for si, seed in enumerate(SEEDS):
                ps_sh = metrics[("ordinary", "FUSE2", t, q, seed)][20]["per_shape"]
                for sh in range(10):
                    ag = ps_sh[sh]["agreement_acc"]; cf = ps_sh[sh]["conflict_acc"]
                    A[t][q][seed][sh] = cf if q < 0.5 - 1e-12 else (ag if q > 0.5 + 1e-12 else 0.5 * (ag + cf))
    Amean = {t: {q: np.mean(np.stack([A[t][q][s] for s in SEEDS], axis=0), axis=0) for q in Q_GRID} for t in TARGETS}
    def pooled_t(t, d):
        if abs(d - 0.5) < 1e-12:
            return Amean[t][0.5]
        return 0.5 * (Amean[t][d] + Amean[t][1 - d])
    M = {d: 0.5 * (pooled_t("color_diff", d) + pooled_t("texture_diff", d)) for d in [0.0, 0.1, 0.25, 0.5]}
    dH1 = M[0.1] - M[0.0]; dH2 = M[0.5] - M[0.1]; dH3 = pooled_t("color_diff", 0.1) - pooled_t("texture_diff", 0.1)
    def full(d1, d2, d3):
        s1 = contrast(d1, "greater"); s2 = contrast(d2, "greater"); s3 = contrast(d3, "two-sided")
        ad = holm([s1["p_raw"], s2["p_raw"], s3["p_raw"]])
        for s, a in zip([s1, s2, s3], ad):
            s["p_holm"] = a; s["reject_holm_0p05"] = a < 0.05
        return {"H1": s1, "H2": s2, "H3": s3}
    pinf = full(dH1, dH2, dH3)
    for h, d in [("H1", dH1), ("H2", dH2), ("H3", dH3)]:
        rec = an["primary_contrasts"][h]
        for k in ["mean", "sd", "t", "p_raw", "p_holm", "ci95_low", "ci95_high", "exact_signflip_p"]:
            if k in rec:
                compare_num(f"primary_{h}_{k}", pinf[h][k], rec[k], 1e-9, errs, cnt)
        compare_num(f"primary_{h}_reject", pinf[h]["reject_holm_0p05"], rec["reject_holm_0p05"], 0, errs, cnt)
        # shape values
        if "shape_values" in rec:
            compare_num(f"primary_{h}_shape_values", [float(x) for x in d], rec["shape_values"], 1e-9, errs, cnt) if False else None
            for sidx, (gv, wv) in enumerate(zip(d, rec["shape_values"])):
                compare_num(f"primary_{h}_shape{sidx}", float(gv), float(wv), 1e-9, errs, cnt)
    # recompute seed ranges and LOSO compare
    for h, kw in [("H1", 0), ("H2", 1), ("H3", 2)]:
        rec = an["primary_contrasts"][h]
        for i, seed in enumerate(SEEDS):
            if h == "H1":
                vals = []
                for sh in range(10):
                    m = 0.5 * (0.5 * (A["color_diff"][0.1][seed][sh] + A["color_diff"][0.9][seed][sh]) +
                               0.5 * (A["texture_diff"][0.1][seed][sh] + A["texture_diff"][0.9][seed][sh]))
                    m0 = 0.5 * (0.5 * (A["color_diff"][0.0][seed][sh] + A["color_diff"][1.0][seed][sh]) +
                                0.5 * (A["texture_diff"][0.0][seed][sh] + A["texture_diff"][1.0][seed][sh]))
                    vals.append(m - m0)
                est = float(np.mean(vals))
            elif h == "H2":
                vals = []
                for sh in range(10):
                    m5 = 0.5 * (A["color_diff"][0.5][seed][sh] + A["texture_diff"][0.5][seed][sh])
                    m1 = 0.5 * (0.5 * (A["color_diff"][0.1][seed][sh] + A["color_diff"][0.9][seed][sh]) +
                                0.5 * (A["texture_diff"][0.1][seed][sh] + A["texture_diff"][0.9][seed][sh]))
                    vals.append(m5 - m1)
                est = float(np.mean(vals))
            else:
                vals = []
                for sh in range(10):
                    vc = 0.5 * (A["color_diff"][0.1][seed][sh] + A["color_diff"][0.9][seed][sh])
                    vt = 0.5 * (A["texture_diff"][0.1][seed][sh] + A["texture_diff"][0.9][seed][sh])
                    vals.append(vc - vt)
                est = float(np.mean(vals))
            compare_num(f"seed_range_{h}_{seed}", est, rec["seed_range"]["per_seed"][str(seed)], 1e-9, errs, cnt)
        # LOSO
        for idx in range(10):
            keep = np.ones(10, bool); keep[idx] = False
            ls = full(dH1[keep], dH2[keep], dH3[keep])[h]
            rec_l = rec["loso_summary"]
            # recompute ranges independently from all 10 drops
        # simple summary check ranges using independent loso loop
        vals_l = []
        for idx in range(10):
            keep = np.ones(10, bool); keep[idx] = False
            vals_l.append(full(dH1[keep], dH2[keep], dH3[keep]))
        means = [v[h]["mean"] for v in vals_l]; ph = [v[h]["p_holm"] for v in vals_l]
        compare_num(f"loso_mean_range_{h}_min", min(means), rec["loso_summary"]["mean_range"][0], 1e-9, errs, cnt)
        compare_num(f"loso_mean_range_{h}_max", max(means), rec["loso_summary"]["mean_range"][1], 1e-9, errs, cnt)
        compare_num(f"loso_pholm_range_{h}_min", min(ph), rec["loso_summary"]["p_holm_range"][0], 1e-9, errs, cnt)
        compare_num(f"loso_pholm_range_{h}_max", max(ph), rec["loso_summary"]["p_holm_range"][1], 1e-9, errs, cnt)
    # compare A point/pooled/M tables and secondary summary
    da = an["distinguishing_accuracy"]
    for t in TARGETS:
        for q in Q_GRID:
            for sh in range(10):
                got = float(Amean[t][q][sh])
                want = float(da["A_seed_mean_by_target_q_shape"][t][str(q)][str(sh)])
                compare_num(f"Amean_{t}_{q}_{sh}", got, want, 1e-10, errs, cnt)
        for delta in [0.0, 0.1, 0.25, 0.5]:
            vals = pooled_t(t, delta)
            rec = da["pooled_by_target_delta"][t][str(delta)]
            compare_num(f"pooled_mean_{t}_{delta}", float(np.mean(vals)), rec["shape_mean"], 1e-10, errs, cnt)
            compare_num(f"pooled_sd_{t}_{delta}", float(np.std(vals, ddof=1)), rec["shape_sd"], 1e-10, errs, cnt)
    for d in [0.0, 0.1, 0.25, 0.5]:
        rec = an["primary_contrasts"]["M_table"][str(d)]
        compare_num(f"M_mean_{d}", float(np.mean(M[d])), rec["shape_mean"], 1e-10, errs, cnt)
        compare_num(f"M_sd_{d}", float(np.std(M[d], ddof=1)), rec["shape_sd"], 1e-10, errs, cnt)
    # secondary selected/calibrated intended U recomputed from saved secondary eval logits + temperatures
    sec_raw_vals = []; sec_cal_vals = []
    for key, run in runs.items():
        variant, arm, target, q, seed = key
        if variant != "ordinary":
            continue
        lg = run["secondary"]["evaluation"].astype(np.float64)
        T = float(run["meta"]["temperature"])
        s_raw = lg[:, 1] - lg[:, 0]
        y = E["yC"] if target == "color_diff" else E["yT"]
        u_raw = LN2 - w_nll(s_raw, y, E["w"])
        u_cal = LN2 - w_nll(s_raw / T, y, E["w"])
        sec_raw_vals.append(u_raw); sec_cal_vals.append(u_cal)
    ssum = an["secondary_summary_descriptive_separate"]["secondary_eval_metrics_summary_ordinary_epoch_selected"]
    compare_num("secondary_raw_mean_u", float(np.mean(sec_raw_vals)), ssum["raw_intended_u_mean"], 1e-10, errs, cnt)
    compare_num("secondary_cal_mean_u", float(np.mean(sec_cal_vals)), ssum["calibrated_intended_u_mean"], 1e-10, errs, cnt)
    csv2 = os.path.join(P, "A3_9E_SECONDARY_TABLES.csv")
    checks["secondary_csv_hash"] = sha_file(csv2) == an["csv_files"]["secondary_csv_sha256"]
    if not checks["secondary_csv_hash"]:
        errs.append("secondary csv hash mismatch")
    # checks: q0 parity, q1 swap, additive
    q0_errs = []; q0_state = 0.0; q0_logit = 0.0; q0_loss = 0.0
    for arm in ARMS:
        for seed in SEEDS:
            c = runs[("ordinary", arm, "color_diff", 0.0, seed)]
            t = runs[("ordinary", arm, "texture_diff", 0.0, seed)]
            for ep in PRIMARY_EPOCHS:
                sdC = torch.load(os.path.join(c["path"], f"state_epoch{ep}.pt"), map_location="cpu", weights_only=False)
                sdT = torch.load(os.path.join(t["path"], f"state_epoch{ep}.pt"), map_location="cpu", weights_only=False)
                for k in sdC:
                    d = float(torch.max(torch.abs(sdC[k].float() - sdT[k].float())).item())
                    q0_state = max(q0_state, d)
                d2 = float(np.max(np.abs(c["primary"][f"evaluation_epoch{ep}"].astype(float) - t["primary"][f"evaluation_epoch{ep}"].astype(float))))
                q0_logit = max(q0_logit, d2)
            hC = c["meta"]["history"]; hT = t["meta"]["history"]
            common = min(len(hC), len(hT))
            q0_loss = max(q0_loss, max(abs(hC[i]["train_loss"] - hT[i]["train_loss"]) for i in range(common)))
    q0_ok = (q0_state == 0.0 and q0_logit == 0.0 and q0_loss == 0.0)
    # q1 swapped check
    q1_state = 0.0; q1_logit = 0.0; q1_sum = 0.0; q1_loss = 0.0; q1_pred = 1.0; q1_ties = 0
    for seed in SEEDS:
        for ord_t, sw_t in [("color_diff", "texture_diff"), ("texture_diff", "color_diff")]:
            o = runs[("ordinary", "FUSE2", ord_t, 1.0, seed)]
            sw = runs[("swapped_head", "FUSE2", sw_t, 1.0, seed)]
            for ep in PRIMARY_EPOCHS:
                sdO = torch.load(os.path.join(o["path"], f"state_epoch{ep}.pt"), map_location="cpu", weights_only=False)
                sdS = torch.load(os.path.join(sw["path"], f"state_epoch{ep}.pt"), map_location="cpu", weights_only=False)
                for k in sdO:
                    exp = sdO[k].flip(0) if k in ("head.weight", "head.bias") else sdO[k]
                    q1_state = max(q1_state, float(torch.max(torch.abs(exp.float() - sdS[k].float())).item()))
                lO = o["primary"][f"evaluation_epoch{ep}"].astype(float); lS = sw["primary"][f"evaluation_epoch{ep}"].astype(float)
                q1_logit = max(q1_logit, float(np.max(np.abs(lS - lO[:, ::-1]))))
                sO = lO[:, 1] - lO[:, 0]; sS = lS[:, 1] - lS[:, 0]
                q1_sum = max(q1_sum, float(np.max(np.abs(sS + sO))))
                q1_ties += int(np.sum(sO == 0) + np.sum(sS == 0))
                pO = (sO > 0).astype(int); pS = (sS > 0).astype(int)
                q1_pred = min(q1_pred, float(np.mean(pS == (1 - pO))))
            hO = o["meta"]["history"]; hS = sw["meta"]["history"]
            q1_loss = max(q1_loss, max(abs(hO[i]["train_loss"] - hS[i]["train_loss"]) for i in range(min(len(hO), len(hS)))))
    q1_ok = (q1_state <= 1e-5 and q1_logit <= 1e-5 and q1_sum <= 1e-5 and q1_loss <= 1e-5 and q1_pred == 1.0 and q1_ties == 0)
    # additive bounds independent
    bids = ev["block_id"]; groups = []; cur = bids[0]; start = 0
    for i in range(1, len(bids)):
        if bids[i] != cur:
            groups.append(np.arange(start, i)); cur = bids[i]; start = i
    groups.append(np.arange(start, len(bids)))
    add_viol = 0.0; add_u = -1e9
    for arm in ["ADD2"]:
        for target in TARGETS:
            for q in Q_GRID:
                for seed in SEEDS:
                    run = runs[("ordinary", arm, target, q, seed)]
                    for ep in PRIMARY_EPOCHS:
                        z = run["primary"][f"evaluation_epoch{ep}"]
                        s = z[:, 1].astype(float) - z[:, 0].astype(float)
                        for y in (E["yC"], E["yT"]):
                            for idx in groups:
                                ww = E["w"][idx] / E["w"][idx].sum()
                                nll = float(np.sum(ww * (np.logaddexp(0.0, s[idx]) - y[idx] * s[idx])))
                                add_viol = max(add_viol, LN2 - nll)
                            add_u = max(add_u, LN2 - w_nll(s, y, E["w"]))
    add_ok = (add_viol <= 1e-6 and add_u <= 1e-6)
    checks["q0_ct_parity_recomputed"] = bool(q0_ok)
    checks["q1_swapped_head_control_recomputed"] = bool(q1_ok)
    checks["additive_bounds_recomputed"] = bool(add_ok)
    compare_num("q0_max_state", q0_state, an["controls"]["q0_ct_parity"]["max_state_diff"], 1e-12, errs, cnt)
    compare_num("q0_max_logit", q0_logit, an["controls"]["q0_ct_parity"]["max_logit_diff"], 1e-12, errs, cnt)
    compare_num("q1_max_state", q1_state, an["controls"]["q1_swapped_head"]["max_state_diff"], 1e-12, errs, cnt)
    compare_num("q1_max_logit", q1_logit, an["controls"]["q1_swapped_head"]["max_logit_diff"], 1e-12, errs, cnt)
    compare_num("add_max_viol", add_viol, an["controls"]["additive_bounds"]["max_block_nll_violation_below_ln2"], 1e-12, errs, cnt)
    compare_num("add_max_u", add_u, an["controls"]["additive_bounds"]["max_aggregate_U"], 1e-12, errs, cnt)
    # replay representative runs
    replay_specs = [
        {"variant": "ordinary", "arm": "ADD2", "target": "color_diff", "q": 0.5, "seed": 42},
        {"variant": "ordinary", "arm": "FUSE2", "target": "texture_diff", "q": 0.5, "seed": 42},
        {"variant": "swapped_head", "arm": "FUSE2", "target": "texture_diff", "q": 1.0, "seed": 42},
    ]
    replays = {}
    replay_ok = True
    for spec in replay_specs:
        key = (spec["variant"], spec["arm"], spec["target"], spec["q"], spec["seed"])
        saved = runs[key]
        rep = replay_run(spec, std_features, roles)
        max_state_diff = 0.0; max_logit_diff = 0.0
        for ep in PRIMARY_EPOCHS:
            sd_saved = torch.load(os.path.join(saved["path"], f"state_epoch{ep}.pt"), map_location="cpu", weights_only=False)
            for k in rep["primary"][ep]["state"]:
                max_state_diff = max(max_state_diff, float(torch.max(torch.abs(rep["primary"][ep]["state"][k].float() - sd_saved[k].float())).item()))
            max_logit_diff = max(max_logit_diff, float(np.max(np.abs(rep["primary"][ep]["logits"].astype(float) - saved["primary"][f"evaluation_epoch{ep}"].astype(float)))))
        sec_diff = float(np.max(np.abs(rep["sec_eval"].astype(float) - saved["secondary"]["evaluation"].astype(float))))
        ok = bool(rep["n_epochs_run"] == saved["meta"]["n_epochs_run"] and rep["selected_epoch"] == saved["meta"]["selected_epoch"]
                  and max_state_diff <= 1e-5 and max_logit_diff <= 1e-5 and sec_diff <= 1e-5
                  and abs(rep["temperature"] - saved["meta"]["temperature"]) <= 1e-6)
        replays[f"{spec['variant']}|{spec['arm']}|{spec['target']}|q{spec['q']:g}|seed{spec['seed']}"] = {
            "n_epochs_run": rep["n_epochs_run"], "selected_epoch": rep["selected_epoch"],
            "temperature": rep["temperature"], "max_abs_state_diff": max_state_diff,
            "max_abs_eval_logit_diff": max_logit_diff, "max_abs_secondary_eval_logit_diff": sec_diff,
            "pass": ok}
        replay_ok = replay_ok and ok
        if not ok:
            errs.append(f"replay failed {spec} max_state={max_state_diff} max_logit={max_logit_diff} sec={sec_diff}")
    checks["representative_training_replays"] = bool(replay_ok)
    # public sanitization
    pub_files = sorted(set(glob.glob(os.path.join(P, "A3_9E_*.md")) + glob.glob(os.path.join(P, "A3_9E_*.json"))
                           + glob.glob(os.path.join(P, "A3_9E_*.csv")) + glob.glob(os.path.join(R, "A3_9E_*.json"))))
    pub_files = [fp for fp in pub_files if os.path.abspath(fp) != os.path.abspath(OUT_R)]
    bad = [os.path.basename(fp) for fp in pub_files if any(tok in open(fp, errors="ignore").read() for tok in ["/panfs", "/home/", "acmmm-data"])]
    checks["public_reports_receipts_sanitized"] = len(bad) == 0
    if bad:
        errs.append(f"public leak {bad}")
    checks["all_verification_checks_passed"] = all(v for k, v in checks.items() if k != "all_verification_checks_passed")
    status = "A3_9E_VERIFY_VERIFIED" if checks["all_verification_checks_passed"] else "A3_9E_VERIFY_FAILED"
    receipt = {"schema_version": "paper_a_a3_9e_verify_receipt_v1", "status": status, "date": "2026-12-28",
               "starting_head": "1a3b101e2de1129f599183fc428bfcd0f16200a9",
               "protocol_sha256": sha_file(PROTO), "freeze_receipt_sha256": sha_file(FREEZE_R),
               "training_receipt_sha256": sha_file(TRAIN_R), "analysis_receipt_sha256": sha_file(ANAL_R),
               "checks": checks, "n_comparisons": cnt[0], "errors": errs[:50], "n_errors": len(errs),
               "forward_verification": {"max_abs_logit_diff": forward_max, "failures": forward_fail},
               "controls_recomputed": {"q0_max_state_diff": q0_state, "q0_max_logit_diff": q0_logit,
                                       "q1_max_state_diff": q1_state, "q1_max_logit_diff": q1_logit,
                                       "q1_max_score_sum": q1_sum, "q1_max_train_loss_diff": q1_loss,
                                       "q1_min_complement_prediction_fraction": q1_pred,
                                       "additive_max_block_violation": add_viol, "additive_max_aggregate_u": add_u,
                                       "identity_max_residuals": max_id},
               "replays": replays, "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - c0}
    json.dump(receipt, open(OUT_R, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks, "n_comparisons": cnt[0], "n_errors": len(errs),
                      "errors": errs[:20], "forward_max": forward_max, "replays": replays,
                      "elapsed_s": receipt["elapsed_s"], "cpu_s": receipt["cpu_s"]}, indent=1))
    if status != "A3_9E_VERIFY_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
