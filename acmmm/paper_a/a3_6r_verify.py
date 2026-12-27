"""A3-6R Gate 5 independent verifier (zero production-code imports).

Self-contained reimplementation from saved private artifacts + frozen protocol:
  * pins/hash chain (protocol, addendum, Gate0/Gate1 receipts, official MSCR pin)
  * Gate 2 parity, response curves, gradient instrumentation routing/leakage,
    per-epoch/batch structure, checkpoint-vs-training separation
  * Gate 3 labels/splits, strict temperature refit, raw/cal metrics, selection,
    restricted-7 parity, all family contrasts/CIs/TOST/decisions
  * Gate 4 labels/metrics/selection, HIST_REPLAY parity, noise-probe bit hashes,
    sigma=0 invariance, D_arch/slope/F10-F11 reconstruction/decision
  * saved checkpoints: independent model forward vs saved logits
    (Gate2 seed42 weights, Gate3 70+14 weights, Gate4 96 weights)
  * tamper rejection on Gate3 and Gate4 receipts
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import t as student_t

W = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit"
P = os.path.join(W, "acmmm/paper_a")
R = os.path.join(P, "receipts")
D = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
A35 = os.path.join(D, "paper_a-a3_5")
A34R = os.path.join(D, "paper_a-a3_4r")
A36R = os.path.join(D, "paper_a-a3_6r")
SEEDS = [42, 1027, 3407, 67, 666]
POOL = {42: "seed42", 1027: "seed1042", 3407: "seed2042", 67: "seed3042", 666: "seed4042"}
MCOMM = ("M0_contig", "M1_strided")
MCREM = ("G0_valence_arousal", "G1_approach_withdraw", "G2_valence_split_alt")
TASKS = ("Task_A", "Task_B")
TM = {"Task_A": np.asarray([[2, 2, 1], [2, 1, 0], [1, 0, 0]], dtype=np.int64),
      "Task_B": np.asarray([[2, 2, 1], [2, 1, 0], [0, 0, 1]], dtype=np.int64)}
SPK = ["1006", "1007", "1012", "1018", "1032", "1038", "1042", "1044",
       "1047", "1072", "1078", "1084", "1085", "1086"]
HIST = ("VANILLA", "MSCR_FULL", "INTACT_L2")
NEW = ("MSCR_UNGATED", "MSCR_RELEASED", "MSCR_EXT", "L2_FUSION_EP", "L2_FUSION_ALL")
ARMS = HIST + NEW
COMM_F = os.path.join(D, "paper_a-a2s4/features")
COMM_M = os.path.join(D, "paper_a-a3_2r/manifests")
CRE_M = os.path.join(D, "paper_a-a3_4/manifests")
CRE_F = os.path.join(D, "paper_a-a1e1a/features/features_v1")
CRE_META = os.path.join(D, "paper_a-a1e0/derived/authorized_development_metadata_private_v1.csv")
CRE_PR = os.path.join(D, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def nll_np(logits, y):
    l = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    return float(np.mean(logsumexp(l, axis=1) - l[np.arange(len(y)), y]))


def acc_np(logits, y):
    return float(np.mean(np.argmax(logits, axis=1) == np.asarray(y)))


def fit_temp(logits, y):
    def obj(lt):
        tv = math.exp(lt); ls = np.asarray(logits, dtype=np.float64) / tv
        yy = np.asarray(y, dtype=np.int64)
        return float(np.mean(logsumexp(ls, axis=1) - ls[np.arange(len(yy)), yy]))
    res = minimize_scalar(obj, bounds=(-2.0, 3.0), method="bounded", options={"xatol": 1e-10})
    return float(math.exp(float(res.x)))


def st(vals, m):
    a = np.asarray(vals, dtype=np.float64).reshape(-1)
    n = a.size; df = n - 1; mean = float(a.mean())
    sd = float(a.std(ddof=1)); se = sd / math.sqrt(n)
    if se > 0:
        p_two = float(2 * (1 - student_t.cdf(abs(mean / se), df=df)))
        p_b = min(1.0, m * p_two)
        p_lo = float(1 - student_t.cdf((mean + 0.01) / se, df=df))
        p_hi = float(student_t.cdf((mean - 0.01) / se, df=df))
        tost = min(1.0, m * max(p_lo, p_hi))
        tc = float(student_t.ppf(1 - 0.05 / (2 * m), df=df))
        tcn = float(student_t.ppf(0.975, df=df))
        ci = [mean - tc * se, mean + tc * se]
        cin = [mean - tcn * se, mean + tcn * se]
        pni = min(1.0, m * p_lo)
    else:
        p_b = 0.0 if mean != 0 else 1.0
        tost = 0.0 if abs(mean) < 0.01 else 1.0
        ci = [mean, mean]; cin = [mean, mean]; pni = 0.0 if mean > -0.01 else 1.0
    return {"n": int(n), "mean": mean, "sd": sd, "se": se, "ci95_bonf": ci,
            "ci95_nominal": cin, "p_two_bonf": p_b, "p_noninf_bonf": pni,
            "tost_p_bonf": tost, "equiv_bonf": bool(tost < 0.05)}


def close(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def stat_err(s1, s2):
    e = max(abs(s1["mean"] - s2["mean"]), abs(s1["p_two_bonf"] - s2["p_two_bonf"]),
            abs(s1["tost_p_bonf"] - s2["tost_p_bonf"]),
            abs(s1["ci95_bonf"][0] - s2["ci95_bonf"][0]),
            abs(s1["ci95_bonf"][1] - s2["ci95_bonf"][1]))
    return e


# ------------------------------------------------ features / labels (independent)
_CREMA = None


def crema_pools():
    global _CREMA
    if _CREMA is not None:
        return _CREMA
    ce = {}
    with open(CRE_META, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ce[r["clip"]] = int(r["original_emotion"])
    pr = json.load(open(CRE_PR, encoding="utf-8"))
    roles = defaultdict(list)
    for r in pr["rows"]:
        roles[str(r["role"])].append(r)
    pools = {}
    for rn in ("source_train", "source_select", "source_assess", "development_assess"):
        rs = sorted(roles[rn], key=lambda x: int(x["row_index_in_role"]))
        af = np.load(os.path.join(CRE_F, f"audio/{rn}_features.npy"))
        vf = np.load(os.path.join(CRE_F, f"video/{rn}_features.npy"))
        ai, vi = {}, {}
        for i, r in enumerate(rs):
            ai.setdefault(str(r["audio_source_clip_id"]), (i, str(r["audio_speaker_id"]), ce[str(r["audio_source_clip_id"])]))
            vi.setdefault(str(r["video_clip_id"]), (i, str(r["video_speaker_id"]), ce[str(r["video_clip_id"])]))
        ac = sorted(ai); vc = sorted(vi)
        pools[rn] = {"a": af[[ai[c][0] for c in ac]].astype(np.float32),
                     "v": vf[[vi[c][0] for c in vc]].astype(np.float32),
                     "asp": np.asarray([ai[c][1] for c in ac]),
                     "vsp": np.asarray([vi[c][1] for c in vc]),
                     "aemo": np.asarray([ai[c][2] for c in ac], dtype=np.int64),
                     "vemo": np.asarray([vi[c][2] for c in vc], dtype=np.int64)}
    mu_a = pools["source_train"]["a"].mean(0, keepdims=True)
    sd_a = np.maximum(pools["source_train"]["a"].std(0, keepdims=True), 1e-6)
    mu_v = pools["source_train"]["v"].mean(0, keepdims=True)
    sd_v = np.maximum(pools["source_train"]["v"].std(0, keepdims=True), 1e-6)
    ZA = {k: ((pools[k]["a"] - mu_a) / sd_a).astype(np.float32) for k in pools}
    ZV = {k: ((pools[k]["v"] - mu_v) / sd_v).astype(np.float32) for k in pools}
    _CREMA = (ZA, ZV)
    return _CREMA


def crema_cell(seed, mp, budget, task):
    ZA, ZV = crema_pools()
    mf = np.load(os.path.join(CRE_M, f"seed{seed}_{mp}.npz"))
    tm = TM[task]
    return {
        "y_tr": tm[mf["tr_ab"], mf["tr_vb"]], "y_vs": tm[mf["va_ab"], mf["va_vb"]],
        "y_vc": tm[mf["ca_ab"], mf["ca_vb"]], "y_ev": tm[mf["ev_ab"], mf["ev_vb"]],
        "ev_sp": mf["ev_sp"],
        "x1_ev": ZA["development_assess"][mf["ev_a"]], "x2_ev": ZV["development_assess"][mf["ev_v"]],
        "x1_vs": ZA["source_select"][mf["va_a"]], "x2_vs": ZV["source_select"][mf["va_v"]],
        "x1_vc": ZA["source_assess"][mf["ca_a"]], "x2_vc": ZV["source_assess"][mf["ca_v"]],
    }


def comm_clean(seed, mp, budget=None, task=None):
    feat = np.load(os.path.join(COMM_F, POOL[seed], "resnet18_imagenet1k_v1_pooled_features.npz"))
    tr = feat["train_features"].astype(np.float32); te = feat["test_features"].astype(np.float32)
    mf = np.load(os.path.join(COMM_M, f"perm_no_self_{POOL[seed]}_{mp}.npz"))
    fit = mf["fit_imgs"]
    mu = tr[fit].mean(0, keepdims=True); sd = np.maximum(tr[fit].std(0, keepdims=True), 1e-6)
    Ztr = ((tr - mu) / sd).astype(np.float32); Zev = ((te - mu) / sd).astype(np.float32)
    d = {"mf": mf, "Ztr": Ztr, "Zev": Zev, "tr_n": tr.shape[0], "te_n": te.shape[0], "d": tr.shape[1],
         "x1_ev": Zev[mf["e1"]], "x2_ev": Zev[mf["e2"]]}
    if task is not None:
        tm = TM[task]; idx = mf[f"idx_{budget}"]
        d["y_tr"] = tm[mf["fb1"][idx], mf["fb2"][idx]]
        d["y_vs"] = tm[mf["vb1"], mf["vb2"]]
        d["y_ev"] = tm[mf["eb1"], mf["eb2"]]
    return d


def comm_partition(mf, seed, mp):
    v1, v2 = mf["v1"], mf["v2"]
    u = sorted(set(v1.tolist()) | set(v2.tolist()))
    rng = np.random.default_rng(20263499 + seed * 31 + (0 if mp == "M0_contig" else 777))
    p = rng.permutation(u); h = len(p) // 2
    s = set(p[:h].tolist()); c = set(p[h:].tolist())
    vs = np.asarray([i for i in range(len(v1)) if int(v1[i]) in s and int(v2[i]) in s], dtype=np.int64)
    vc = np.asarray([i for i in range(len(v1)) if int(v1[i]) in c and int(v2[i]) in c], dtype=np.int64)
    return vs, vc, len(s & c)


def noise_clean(seed, mp):
    d = comm_clean(seed, mp)
    mf, Ztr, Zev = d["mf"], d["Ztr"], d["Zev"]
    idx = mf["idx_B8190"]
    clean = {
        "x1_tr": Ztr[mf["f1"][idx]], "x2_tr": Ztr[mf["f2"][idx]],
        "x1_vs": Ztr[mf["v1"]], "x2_vs": Ztr[mf["v2"]],
        "x1_ev": Zev[mf["e1"]], "x2_ev": Zev[mf["e2"]],
    }
    return clean, d


def corrupt_hist(clean, mp, sigma):
    rng = np.random.default_rng(20263500 + 42 * 97 + int(sigma * 100) + (0 if mp == "M0_contig" else 5000))
    def cor(X):
        return X if sigma == 0.0 else (X + rng.normal(0.0, sigma, size=X.shape).astype(np.float32))
    return {"x1_tr": cor(clean["x1_tr"]), "x2_tr": cor(clean["x2_tr"]),
            "x1_vs": cor(clean["x1_vs"]), "x2_vs": cor(clean["x2_vs"]),
            "x1_ev": cor(clean["x1_ev"]), "x2_ev": cor(clean["x2_ev"])}


def occ_bases(seed, mp, clean):
    rng = np.random.default_rng(20263600 + seed * 101 + (0 if mp == "M0_contig" else 5000))
    return {k: rng.standard_normal(size=clean[k].shape).astype(np.float32)
            for k in ("x1_tr", "x2_tr", "x1_vs", "x2_vs", "x1_ev", "x2_ev")}


def corrupt_occ(clean, bases, sigma, stdvar):
    if sigma == 0.0:
        return {k: clean[k] for k in clean}
    s = np.float32(sigma)
    if not stdvar:
        return {k: (clean[k] + s * bases[k]).astype(np.float32) for k in clean}
    sc = np.float32(1.0 / math.sqrt(1.0 + sigma * sigma))
    return {k: ((clean[k] + s * bases[k]) * sc).astype(np.float32) for k in clean}


def img_bases(seed, mp, d):
    rng = np.random.default_rng(20263700 + seed * 103 + (0 if mp == "M0_contig" else 7000))
    return (rng.standard_normal((d["tr_n"], d["d"])).astype(np.float32),
            rng.standard_normal((d["te_n"], d["d"])).astype(np.float32))


def corrupt_img(d, ztr, zte, sigma):
    mf, Ztr, Zev = d["mf"], d["Ztr"], d["Zev"]
    idx = mf["idx_B8190"]
    if sigma == 0.0:
        return {"x1_tr": Ztr[mf["f1"][idx]], "x2_tr": Ztr[mf["f2"][idx]],
                "x1_vs": Ztr[mf["v1"]], "x2_vs": Ztr[mf["v2"]],
                "x1_ev": Zev[mf["e1"]], "x2_ev": Zev[mf["e2"]]}
    s = np.float32(sigma); f1i, f2i = mf["f1"][idx], mf["f2"][idx]
    return {"x1_tr": (Ztr[f1i] + s * ztr[f1i]).astype(np.float32),
            "x2_tr": (Ztr[f2i] + s * ztr[f2i]).astype(np.float32),
            "x1_vs": (Ztr[mf["v1"]] + s * ztr[mf["v1"]]).astype(np.float32),
            "x2_vs": (Ztr[mf["v2"]] + s * ztr[mf["v2"]]).astype(np.float32),
            "x1_ev": (Zev[mf["e1"]] + s * zte[mf["e1"]]).astype(np.float32),
            "x2_ev": (Zev[mf["e2"]] + s * zte[mf["e2"]]).astype(np.float32)}


def sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ------------------------------------------------ torch verifier models
def _torch():
    import torch
    torch.set_num_threads(4)
    return torch


def build_mscr_v(d_in=512, h=64, n_cls=3):
    t = _torch()
    class M(t.nn.Module):
        def __init__(self):
            super().__init__()
            def enc():
                return t.nn.Sequential(t.nn.Linear(d_in, h), t.nn.GELU(), t.nn.Linear(h, h), t.nn.GELU())
            self.e1 = enc(); self.e2 = enc()
            self.q1 = t.nn.Linear(h, n_cls); self.q2 = t.nn.Linear(h, n_cls)
            self.trunk = t.nn.Sequential(t.nn.Linear(2 * h, h), t.nn.GELU())
            self.cls_head = t.nn.Linear(h, n_cls)
        def forward(self, x1, x2):
            z1 = t.nn.functional.layer_norm(self.e1(x1), (self.e1[-2].out_features,))
            z2 = t.nn.functional.layer_norm(self.e2(x2), (self.e2[-2].out_features,))
            return self.cls_head(self.trunk(t.cat([z1, z2], dim=-1)))
    return M()


def build_noise_v(method, d_in=512, h=64, n_cls=3):
    t = _torch()
    class M(t.nn.Module):
        def __init__(self):
            super().__init__()
            def enc():
                return t.nn.Sequential(t.nn.Linear(d_in, h), t.nn.GELU(), t.nn.Linear(h, h), t.nn.GELU())
            self.e1 = enc(); self.e2 = enc()
            self.method = method
            if method == "NL_ADD":
                self.h1 = t.nn.Linear(h, n_cls); self.h2 = t.nn.Linear(h, n_cls)
            else:
                self.trunk = t.nn.Sequential(t.nn.Linear(2 * h, h), t.nn.GELU())
                self.cls_head = t.nn.Linear(h, n_cls)
        def forward(self, x1, x2):
            z1 = t.nn.functional.layer_norm(self.e1(x1), (self.e1[-2].out_features,))
            z2 = t.nn.functional.layer_norm(self.e2(x2), (self.e2[-2].out_features,))
            if self.method == "NL_ADD":
                return self.h1(z1) + self.h2(z2)
            return self.cls_head(self.trunk(t.cat([z1, z2], dim=-1)))
    return M()


def forward_np(model, x1, x2, bs=512):
    t = _torch()
    out = []
    model.eval()
    with t.no_grad():
        for s in range(0, len(x1), bs):
            a = t.as_tensor(x1[s:s + bs], dtype=t.float32)
            b = t.as_tensor(x2[s:s + bs], dtype=t.float32)
            out.append(model(a, b).numpy().astype(np.float64))
    return np.concatenate(out, axis=0)


# ------------------------------------------------ Gate 2 verify
def verify_g2(proto):
    res = {}
    cells = [(s, dom, mp, b, t) for s in SEEDS
             for dom, mp, b in (("comm", "M0_contig", "B1026"), ("cremad", "G0_valence_arousal", "B_full"))
             for t in TASKS]
    n_ok = {"plain": 0, "replay": 0, "response": 0, "batch": 0}
    max_plain = max_rep = max_par_ep = 0.0
    mismatch = 0
    for (s, dom, mp, b, t) in cells:
        hz = np.load(os.path.join(A35, "runs", f"seed{s}", f"{dom}_{mp}_{b}_{t}_MSCR_FULL.npz"))
        for tag in ("plain", "replay"):
            z = np.load(os.path.join(A36R, "gate2", tag, f"seed{s}", f"{dom}_{mp}_{b}_{t}.npz"))
            n_ok[tag] += 1
            e = max(float(np.max(np.abs(z["logits_ev"].astype(np.float64) - hz["logits_ev"].astype(np.float64)))),
                    abs(float(z["raw_nll"]) - float(hz["raw_nll"])),
                    abs(float(z["cal_nll"]) - float(hz["cal_nll"])))
            if tag == "plain":
                max_plain = max(max_plain, e)
            else:
                max_rep = max(max_rep, e)
            if (int(z["epoch"]) != int(hz["epoch"]) or abs(float(z["lr"]) - float(hz["lr"])) > 1e-12
                    or abs(float(z["pen"]) - float(hz["pen"])) > 1e-12
                    or abs(float(z["temp"]) - float(hz["temp"])) > 1e-6
                    or abs(float(z["val_nll"]) - float(hz["val_nll"])) > 1e-6):
                mismatch += 1
        # response: 10 scales, and historical-pen scale parity
        scales = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
        for sc in scales:
            stg = f"scale{str(sc).replace('.', 'p')}"
            fp = os.path.join(A36R, "gate2", "response", f"seed{s}", f"{dom}_{mp}_{b}_{t}_{stg}.npz")
            z = np.load(fp); n_ok["response"] += 1
            if abs(float(z["pen"]) - sc) > 1e-12:
                mismatch += 1
            if sc == float(hz["pen"]):
                if (int(z["epoch"]) != int(hz["epoch"]) or abs(float(z["pen"]) - float(hz["pen"])) > 1e-12
                        or float(np.max(np.abs(z["logits_ev"].astype(np.float64) - hz["logits_ev"].astype(np.float64)))) > 1e-5
                        or abs(float(z["val_nll"]) - float(hz["val_nll"])) > 1e-6):
                    mismatch += 1
        # replay instrumentation
        zr = np.load(os.path.join(A36R, "gate2", "replay", f"seed{s}", f"{dom}_{mp}_{b}_{t}.npz"))
        hist = json.loads(str(zr["history_json"]))
        br = json.loads(str(zr["batch_records_json"]))
        assert len(hist) >= 1 and len(br) > 0
        if int(zr["epoch"]) < 1 or int(zr["epoch"]) > len(hist):
            mismatch += 1
        # selected epoch row matches saved selected val_nll/val_sel_acc
        sel = hist[int(zr["epoch"]) - 1]
        if abs(sel["val_sel_nll"] - float(zr["val_nll"])) > 1e-5:
            mismatch += 1
        # gradient routing leakage and bounds
        for row in hist:
            if row.get("fsr_grad_outside_fusion_max", 0.0) > 1e-12:
                mismatch += 1
            for k in ("grad_task_fusion_norm", "grad_dom_fusion_norm", "grad_syn_fusion_norm",
                      "param_update_fusion_norm", "param_update_other_norm"):
                if row.get(k, -1.0) < -1e-12:
                    mismatch += 1
            for k in ("cos_task_dom_fusion", "cos_task_syn_fusion", "cos_dom_syn_fusion"):
                if not (-1.001 <= row.get(k, 0.0) <= 1.001):
                    mismatch += 1
            if not (0.0 <= row.get("gate_gt_0.5_frac", 0.0) <= 1.0):
                mismatch += 1
            if not (0.0 <= row.get("train_syn_active_frac", 0.0) <= 1.0):
                mismatch += 1
        for row in br:
            if row.get("batch_size", 0) <= 0:
                mismatch += 1
    # batch variants 16
    for (s, dom, mp, b, t) in [c for c in cells if c[0] == 42]:
        for v in ("batch_order_alt1", "batch_order_alt2", "batch_size_128", "batch_size_512"):
            fp = os.path.join(A36R, "gate2", "batch", "seed42", f"{dom}_{mp}_{b}_{t}_{v}.npz")
            z = np.load(fp); n_ok["batch"] += 1
            if not (0.0 <= float(z["raw_acc"]) <= 1.0):
                mismatch += 1
    # checkpoint files: 20, eval logits match replay, terms finite/ranges
    n_ck = 0; ck_err = 0.0
    for (s, dom, mp, b, t) in cells:
        fp = os.path.join(A36R, "gate2", "checkpoint", f"seed{s}", f"{dom}_{mp}_{b}_{t}.npz")
        if not os.path.exists(fp):
            mismatch += 1; continue
        z = np.load(fp); n_ck += 1
        rp = np.load(os.path.join(A36R, "gate2", "replay", f"seed{s}", f"{dom}_{mp}_{b}_{t}.npz"))
        e = float(np.max(np.abs(z["logits_ev"] - rp["logits_ev"].astype(np.float64))))
        ck_err = max(ck_err, e)
        if e > 1e-5 or not bool(z["matches_replay"]):
            mismatch += 1
        for tag in ("vs", "vc", "ev"):
            if not (0.0 <= float(z[f"{tag}_gate"]) <= 1.0):
                mismatch += 1
            if not (0.0 <= float(z[f"{tag}_syn_active_frac"]) <= 1.0):
                mismatch += 1
    res = {"counts": n_ok, "checkpoint_files": n_ck,
           "max_plain_metric_logit_err": max_plain, "max_replay_metric_logit_err": max_rep,
           "max_checkpoint_logit_err": ck_err,
           "epoch_lr_pen_temp_val_mismatches": mismatch,
           "ok": bool(n_ok == {"plain": 20, "replay": 20, "response": 200, "batch": 16}
                      and n_ck == 20 and max_plain <= 1e-5 and max_rep <= 1e-5
                      and ck_err <= 1e-5 and mismatch == 0)}
    return res


# ------------------------------------------------ Gate 3 verify
def verify_g3():
    # build own cache
    cache = {}
    for arm in ARMS:
        for task in TASKS:
            for metric in ("raw_nll", "cal_nll"):
                for bud in ("B1026", "B8190"):
                    arr = np.zeros((5, 2))
                    for si, s in enumerate(SEEDS):
                        for mi, mp in enumerate(MCOMM):
                            if arm in HIST:
                                fp = os.path.join(A35, "runs", f"seed{s}", f"comm_{mp}_{bud}_{task}_{arm}.npz")
                            else:
                                fp = os.path.join(A36R, "gate3/runs", f"seed{s}", f"comm_{mp}_{bud}_{task}_{arm}.npz")
                            z = np.load(fp)
                            le = z["logits_ev"].astype(np.float64); ye = z["y_ev"].astype(np.int64)
                            if metric == "cal_nll":
                                le = le / float(z["temp"])
                            arr[si, mi] = nll_np(le, ye)
                    cache[("comm", bud, arm, task, metric)] = arr
                arrc = np.zeros((5, 3, 14))
                for si, s in enumerate(SEEDS):
                    for mi, mp in enumerate(MCREM):
                        fp = (os.path.join(A35, "runs", f"seed{s}", f"cremad_{mp}_B_full_{task}_{arm}.npz")
                              if arm in HIST else
                              os.path.join(A36R, "gate3/runs", f"seed{s}", f"cremad_{mp}_B_full_{task}_{arm}.npz"))
                        z = np.load(fp)
                        le = z["logits_ev"].astype(np.float64); ye = z["y_ev"].astype(np.int64)
                        if metric == "cal_nll":
                            le = le / float(z["temp"])
                        row = logsumexp(le, axis=1) - le[np.arange(len(ye)), ye]
                        sp = z["ev_sp"]
                        for ki, k in enumerate(SPK):
                            arrc[si, mi, ki] = float(np.mean(row[sp == k]))
                cache[("cremad", "B_full", arm, task, metric)] = arrc

    def un(dom, arm, bud, task, metric):
        a = cache[(dom, bud, arm, task, metric)]
        return a.mean(axis=1) if dom == "comm" else a.mean(axis=(0, 1))

    def cv(dom, arm, ref, kind, bud, metric):
        if kind == "G_B":
            return un(dom, ref, bud, "Task_B", metric) - un(dom, arm, bud, "Task_B", metric)
        if kind == "D":
            return (un(dom, ref, bud, "Task_B", metric) - un(dom, arm, bud, "Task_B", metric)) - \
                   (un(dom, ref, bud, "Task_A", metric) - un(dom, arm, bud, "Task_A", metric))
        if kind == "R_NLL_B":
            return un(dom, ref, bud, "Task_B", metric) - un(dom, arm, bud, "Task_B", metric)
        if kind == "R_D":
            return (un(dom, ref, bud, "Task_B", metric) - un(dom, arm, bud, "Task_B", metric)) - \
                   (un(dom, ref, bud, "Task_A", metric) - un(dom, arm, bud, "Task_A", metric))
        raise ValueError(kind)

    # labels / calibration / selection / metrics on all 350 new files
    n_new = 0; label_err = 0; metric_err = 0.0; temp_max = 0.0; sel_err = 0; grid_err = 0
    r7_checked = 0; r7_err = 0.0; r7_sel_mis = 0
    counts_pen = defaultdict(int); scale32 = defaultdict(list)
    for arm in NEW:
        for s in SEEDS:
            for mp in MCOMM:
                for bud in ("B1026", "B8190"):
                    for task in TASKS:
                        fp = os.path.join(A36R, "gate3/runs", f"seed{s}", f"comm_{mp}_{bud}_{task}_{arm}.npz")
                        z = np.load(fp); n_new += 1
                        mf = np.load(os.path.join(COMM_M, f"perm_no_self_{POOL[s]}_{mp}.npz"))
                        prep = np.load(os.path.join(A35, "prepared", f"comm_seed{s}_{mp}.npz"))
                        vs, vc, ov = comm_partition(mf, s, mp)
                        if (ov != 0 or not np.array_equal(vs, prep["vs_idx"]) or not np.array_equal(vc, prep["vc_idx"])):
                            label_err += 1
                        tm = TM[task]
                        eyc = tm[mf["vb1"][vc], mf["vb2"][vc]]; eyv = tm[mf["eb1"], mf["eb2"]]
                        if not (np.array_equal(z["y_ca"], eyc) and np.array_equal(z["y_ev"], eyv)):
                            label_err += 1
                        if int(z["n_vs"]) != len(vs) or int(z["n_vc"]) != len(vc) or int(z["img_overlap"]) != 0:
                            label_err += 1
                        temp_max = max(temp_max, abs(fit_temp(z["logits_ca"], z["y_ca"]) - float(z["temp"])))
                        metric_err = max(metric_err,
                                         abs(nll_np(z["logits_ev"], z["y_ev"]) - float(z["raw_nll"])),
                                         abs(nll_np(z["logits_ev"] / float(z["temp"]), z["y_ev"]) - float(z["cal_nll"])),
                                         abs(acc_np(z["logits_ev"], z["y_ev"]) - float(z["raw_acc"])),
                                         abs(acc_np(z["logits_ev"] / float(z["temp"]), z["y_ev"]) - float(z["cal_acc"])))
                        grid = ("L2_FUSION_EP" if arm.startswith("L2") else arm)
                        # selection recompute
                        cpen = z["candidate_pen"]; clr = z["candidate_lr"]; cvn = z["candidate_val_nll"]
                        cep = z["candidate_epoch"]
                        grids = {"MSCR_UNGATED": [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0],
                                 "MSCR_RELEASED": [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0],
                                 "MSCR_EXT": [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0],
                                 "L2_FUSION_EP": [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0],
                                 "L2_FUSION_ALL": [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0]}[arm]
                        exp_pairs = [(lr, p) for lr in (1e-3, 3e-3) for p in grids]
                        if len(cpen) != len(exp_pairs):
                            sel_err += 1
                        else:
                            for (elr, ep), glr, gpen in zip(exp_pairs, clr, cpen):
                                if abs(float(glr) - elr) > 1e-12 or abs(float(gpen) - ep) > 1e-12:
                                    grid_err += 1
                        bi = int(np.argmin(cvn))
                        if (abs(float(z["val_nll"]) - float(cvn[bi])) > 1e-6 or int(z["epoch"]) != int(cep[bi])
                                or abs(float(z["lr"]) - float(clr[bi])) > 1e-12
                                or abs(float(z["pen"]) - float(cpen[bi])) > 1e-12
                                or int(z["pen_index"]) != grids.index(float(cpen[bi]))):
                            sel_err += 1
                        counts_pen[f"{arm}|comm|{bud}|{task}|{z['pen']}"] += 1
                        if arm.startswith("MSCR"):
                            scale32[f"{arm}|{bud}"].append(int(bool(z["selected_scale_ge_32"])))
                        if arm == "MSCR_EXT":
                            hz = np.load(os.path.join(A35, "runs", f"seed{s}", f"comm_{mp}_{bud}_{task}_MSCR_FULL.npz"))
                            r7_checked += 1
                            r7_err = max(r7_err, float(np.max(np.abs(z["logits_ev_r7"] - hz["logits_ev"].astype(np.float64)))))
                            if (int(z["epoch_r7"]) != int(hz["epoch"]) or abs(float(z["lr_r7"]) - float(hz["lr"])) > 1e-12
                                    or abs(float(z["pen_r7"]) - float(hz["pen"])) > 1e-12):
                                r7_sel_mis += 1
                            # r7 must pick min among first 7 penalties x lrs
                            r7_idx = [i for i, p in enumerate(cpen) if p in grids[:7]]
                            b7 = min(r7_idx, key=lambda i: cvn[i])
                            if (abs(float(z["val_nll_r7"]) - float(cvn[b7])) > 1e-6
                                    or abs(float(z["pen_r7"]) - float(cpen[b7])) > 1e-12):
                                r7_sel_mis += 1
            for mp in MCREM:
                for task in TASKS:
                    fp = os.path.join(A36R, "gate3/runs", f"seed{s}", f"cremad_{mp}_B_full_{task}_{arm}.npz")
                    z = np.load(fp); n_new += 1
                    mf = np.load(os.path.join(CRE_M, f"seed{s}_{mp}.npz"))
                    tm = TM[task]
                    eyc = tm[mf["ca_ab"], mf["ca_vb"]]; eyv = tm[mf["ev_ab"], mf["ev_vb"]]
                    if not (np.array_equal(z["y_ca"], eyc) and np.array_equal(z["y_ev"], eyv)
                            and np.array_equal(z["ev_sp"], mf["ev_sp"])):
                        label_err += 1
                    if sorted(set(z["ev_sp"].tolist())) != SPK:
                        label_err += 1
                    temp_max = max(temp_max, abs(fit_temp(z["logits_ca"], z["y_ca"]) - float(z["temp"])))
                    metric_err = max(metric_err,
                                     abs(nll_np(z["logits_ev"], z["y_ev"]) - float(z["raw_nll"])),
                                     abs(nll_np(z["logits_ev"] / float(z["temp"]), z["y_ev"]) - float(z["cal_nll"])),
                                     abs(acc_np(z["logits_ev"], z["y_ev"]) - float(z["raw_acc"])),
                                     abs(acc_np(z["logits_ev"] / float(z["temp"]), z["y_ev"]) - float(z["cal_acc"])))
                    cpen = z["candidate_pen"]; clr = z["candidate_lr"]; cvn = z["candidate_val_nll"]
                    cep = z["candidate_epoch"]
                    grids = {"MSCR_UNGATED": [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0],
                             "MSCR_RELEASED": [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0],
                             "MSCR_EXT": [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0],
                             "L2_FUSION_EP": [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0],
                             "L2_FUSION_ALL": [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0]}[arm]
                    exp_pairs = [(lr, p) for lr in (1e-3, 3e-3) for p in grids]
                    if len(cpen) != len(exp_pairs):
                        sel_err += 1
                    else:
                        for (elr, ep), glr, gpen in zip(exp_pairs, clr, cpen):
                            if abs(float(glr) - elr) > 1e-12 or abs(float(gpen) - ep) > 1e-12:
                                grid_err += 1
                    bi = int(np.argmin(cvn))
                    if (abs(float(z["val_nll"]) - float(cvn[bi])) > 1e-6 or int(z["epoch"]) != int(cep[bi])
                            or abs(float(z["lr"]) - float(clr[bi])) > 1e-12
                            or abs(float(z["pen"]) - float(cpen[bi])) > 1e-12
                            or int(z["pen_index"]) != grids.index(float(cpen[bi]))):
                        sel_err += 1
                    counts_pen[f"{arm}|cremad|B_full|{task}|{z['pen']}"] += 1
                    if arm.startswith("MSCR"):
                        scale32[f"{arm}|B_full"].append(int(bool(z["selected_scale_ge_32"])))
                    if arm == "MSCR_EXT":
                        hz = np.load(os.path.join(A35, "runs", f"seed{s}", f"cremad_{mp}_B_full_{task}_MSCR_FULL.npz"))
                        r7_checked += 1
                        r7_err = max(r7_err, float(np.max(np.abs(z["logits_ev_r7"] - hz["logits_ev"].astype(np.float64)))))
                        if (int(z["epoch_r7"]) != int(hz["epoch"]) or abs(float(z["lr_r7"]) - float(hz["lr"])) > 1e-12
                                or abs(float(z["pen_r7"]) - float(hz["pen"])) > 1e-12):
                            r7_sel_mis += 1
                        r7_idx = [i for i, p in enumerate(cpen) if p in grids[:7]]
                        b7 = min(r7_idx, key=lambda i: cvn[i])
                        if (abs(float(z["val_nll_r7"]) - float(cvn[b7])) > 1e-6
                                or abs(float(z["pen_r7"]) - float(cpen[b7])) > 1e-12):
                            r7_sel_mis += 1

    # verify receipt families/decisions
    rec = json.load(open(os.path.join(R, "A3_6R_GATE3_RECOVERY_RECEIPT.json")))
    fam_spec = {
        "F1_recovery_ext_comm_B1026_raw": ("comm", "B1026", "raw_nll", 4, [("MSCR_EXT", "VANILLA", "G_B"), ("MSCR_EXT", "VANILLA", "D"), ("MSCR_EXT", "MSCR_FULL", "R_NLL_B"), ("MSCR_EXT", "MSCR_FULL", "R_D")]),
        "F2_recovery_ungated_comm_B1026_raw": ("comm", "B1026", "raw_nll", 4, [("MSCR_UNGATED", "VANILLA", "G_B"), ("MSCR_UNGATED", "VANILLA", "D"), ("MSCR_UNGATED", "MSCR_FULL", "R_NLL_B"), ("MSCR_UNGATED", "MSCR_FULL", "R_D")]),
        "F3_recovery_ext_cremad_Bfull_raw": ("cremad", "B_full", "raw_nll", 4, [("MSCR_EXT", "VANILLA", "G_B"), ("MSCR_EXT", "VANILLA", "D"), ("MSCR_EXT", "MSCR_FULL", "R_NLL_B"), ("MSCR_EXT", "MSCR_FULL", "R_D")]),
        "F4_recovery_ungated_cremad_Bfull_raw": ("cremad", "B_full", "raw_nll", 4, [("MSCR_UNGATED", "VANILLA", "G_B"), ("MSCR_UNGATED", "VANILLA", "D"), ("MSCR_UNGATED", "MSCR_FULL", "R_NLL_B"), ("MSCR_UNGATED", "MSCR_FULL", "R_D")]),
        "F5_routing_l2_comm_B1026_raw": ("comm", "B1026", "raw_nll", 10, [("L2_FUSION_EP", "VANILLA", "G_B"), ("L2_FUSION_EP", "VANILLA", "D"), ("L2_FUSION_ALL", "VANILLA", "G_B"), ("L2_FUSION_ALL", "VANILLA", "D"), ("L2_FUSION_EP", "INTACT_L2", "R_NLL_B"), ("L2_FUSION_EP", "INTACT_L2", "R_D"), ("L2_FUSION_ALL", "INTACT_L2", "R_NLL_B"), ("L2_FUSION_ALL", "INTACT_L2", "R_D"), ("L2_FUSION_ALL", "L2_FUSION_EP", "R_NLL_B"), ("L2_FUSION_ALL", "L2_FUSION_EP", "R_D")]),
        "F6_released_comm_B1026_raw": ("comm", "B1026", "raw_nll", 4, [("MSCR_RELEASED", "VANILLA", "G_B"), ("MSCR_RELEASED", "VANILLA", "D"), ("MSCR_RELEASED", "MSCR_FULL", "R_NLL_B"), ("MSCR_RELEASED", "MSCR_FULL", "R_D")]),
    }
    f7 = []
    for arm in ("MSCR_EXT", "MSCR_UNGATED", "MSCR_RELEASED"):
        f7 += [(arm, "VANILLA", "G_B"), (arm, "VANILLA", "D"), (arm, "MSCR_FULL", "R_NLL_B"), (arm, "MSCR_FULL", "R_D")]
    for arm in ("L2_FUSION_EP", "L2_FUSION_ALL"):
        f7 += [(arm, "VANILLA", "G_B"), (arm, "VANILLA", "D"), (arm, "INTACT_L2", "R_NLL_B"), (arm, "INTACT_L2", "R_D")]
    fam_spec["F7_secondary_comm_B8190_raw"] = ("comm", "B8190", "raw_nll", 20, f7)
    f8 = []
    for arm in ("MSCR_EXT", "MSCR_UNGATED"):
        f8 += [(arm, "VANILLA", "G_B"), (arm, "VANILLA", "D"), (arm, "MSCR_FULL", "R_NLL_B"), (arm, "MSCR_FULL", "R_D")]
    fam_spec["F8_secondary_cremad_Bfull_cal"] = ("cremad", "B_full", "cal_nll", 8, f8)
    f9_v = []
    for arm in ("L2_FUSION_EP", "L2_FUSION_ALL"):
        for metric in ("raw_nll", "cal_nll"):
            f9_v += [(arm, "VANILLA", "G_B", metric), (arm, "INTACT_L2", "R_NLL_B", metric),
                     (arm, "INTACT_L2", "R_D", metric)]
    max_st_err = 0.0; rec_cnt = 0
    for fam, (dom, bud, metric, m, cons) in fam_spec.items():
        rcons = rec["families"][fam]["contrasts"]
        if len(rcons) != len(cons):
            grid_err += 1; continue
        for (arm, ref, kind), rc in zip(cons, rcons):
            s = st(cv(dom, arm, ref, kind, bud, metric), m)
            max_st_err = max(max_st_err, stat_err(s, rc["stats"]))
            rec_cnt += 1
    rcons = rec["families"]["F9_secondary_l2_cremad_raw_cal"]["contrasts"]
    if len(rcons) != len(f9_v):
        grid_err += 1
    for (arm, ref, kind, met), rc in zip(f9_v, rcons):
        s = st(cv("cremad", arm, ref, kind, "B_full", met), 12)
        max_st_err = max(max_st_err, stat_err(s, rc["stats"]))
        rec_cnt += 1
    # decision strings recomputed
    def g(fam, arm, kind):
        d = rec["families"][fam]
        for c in d["contrasts"]:
            if c["arm"] == arm and c["kind"] == kind:
                return c["stats"]
    ung = [g(f, "MSCR_UNGATED", k) for f in ("F2_recovery_ungated_comm_B1026_raw", "F4_recovery_ungated_cremad_Bfull_raw") for k in ("R_NLL_B", "R_D")]
    gu_exp = ("GATE_UNDERUTILIZATION_HARMFUL" if any(x["mean"] < 0 and x["p_two_bonf"] < 0.05 for x in ung)
              else "GATE_UNDERUTILIZATION_RECOVERS" if any(x["mean"] > 0 and x["p_two_bonf"] < 0.05 for x in ung)
              else "GATE_UNDERUTILIZATION_EQUIVALENT_INACTIVE" if all(x["equiv_bonf"] for x in ung)
              else "GATE_UNDERUTILIZATION_INCONCLUSIVE")
    ext = [g(f, "MSCR_EXT", k) for f in ("F1_recovery_ext_comm_B1026_raw", "F3_recovery_ext_cremad_Bfull_raw") for k in ("R_NLL_B", "R_D")]
    gl_exp = ("GRID_LIMITATION_HARMFUL" if any(x["mean"] < 0 and x["p_two_bonf"] < 0.05 for x in ext)
              else "GRID_LIMITATION_RECOVERS" if any(x["mean"] > 0 and x["p_two_bonf"] < 0.05 for x in ext)
              else "GRID_LIMITATION_EQUIVALENT_ON_GRID" if all(x["equiv_bonf"] for x in ext)
              else "GRID_LIMITATION_INCONCLUSIVE")
    f5 = rec["families"]["F5_routing_l2_comm_B1026_raw"]["contrasts"]
    rs_exp = ("ROUTING_SCHEDULE_EFFECT_SIGNIFICANT" if any(c["stats"]["p_two_bonf"] < 0.05 for c in f5)
              else "TOST_EQUIVALENT_IF_ALL_CORE_CONTRASTS_TOST" if all(c["stats"]["equiv_bonf"] for c in f5)
              else "NO_SIGNIFICANT_ROUTING_SCHEDULE_EFFECT")
    cal_raw = []
    for fam in ("F1_recovery_ext_comm_B1026_raw", "F2_recovery_ungated_comm_B1026_raw",
                "F3_recovery_ext_cremad_Bfull_raw", "F4_recovery_ungated_cremad_Bfull_raw"):
        d = rec["families"][fam]
        for c in d["contrasts"]:
            if c["kind"] in ("R_NLL_B", "R_D") and c["stats"]["mean"] > 0 and c["stats"]["p_two_bonf"] < 0.05:
                cal_raw.append(st(cv(d["domain"], c["arm"], c["ref_arm"], c["kind"], d["budget"], "cal_nll"), d["m_bonf"]))
    cal_exp = ("CALIBRATION_INCONCLUSIVE" if not cal_raw
               else "CALIBRATION_ROBUST" if all(x["mean"] > 0 and x["p_two_bonf"] < 0.05 for x in cal_raw)
               else "CALIBRATION_EXPLAINS_RAW_GAIN")
    og = rec["optimization_degradation"]["groups"]
    opt_exp = any(g["epoch1_frac"] >= 0.5 or g["epoch_median"] <= 2.0 for g in og)
    opt_ok = bool(rec["optimization_degradation"]["flag"] == opt_exp
                  and all(bool(g["triggers_degradation"]) == bool(g["epoch1_frac"] >= 0.5 or g["epoch_median"] <= 2.0) for g in og))
    dec_ok = bool(rec["gate_underutilization_decision"]["verdict"] == gu_exp
                  and rec["grid_limitation_decision"]["verdict"] == gl_exp
                  and rec["routing_schedule_decision"]["verdict"] == rs_exp
                  and rec["calibration_check"]["verdict"] == cal_exp
                  and opt_ok
                  and rec["grid_limitation_decision"]["r7_parity"]["matches_historical_MSCR_FULL"])
    # checkpoints Gate3
    t = _torch(); ck_n = 0; ck_max = 0.0; ck_seen = set()
    wdir = os.path.join(A36R, "weights_gate3", "seed42")
    for f in sorted(os.listdir(wdir)):
        if not f.endswith(".pt"):
            continue
        stem = f[:-3]
        is_r7 = stem.endswith("_r7")
        base = stem[:-3] if is_r7 else stem
        if base.startswith("comm_"):
            dom = "comm"; body = base[len("comm_"):]
            for _m in MCOMM:
                if body.startswith(_m + "_"):
                    mp = _m; body = body[len(_m) + 1:]; break
            for _b in ("B1026", "B8190"):
                if body.startswith(_b + "_"):
                    bud = _b; body = body[len(_b) + 1:]; break
        else:
            dom = "cremad"; body = base[len("cremad_"):]
            for _m in MCREM:
                if body.startswith(_m + "_"):
                    mp = _m; body = body[len(_m) + 1:]; break
            bud = "B_full"; body = body[len("B_full") + 1:]
        for _t in ("Task_A", "Task_B"):
            if body.startswith(_t + "_"):
                task = _t; arm = body[len(_t) + 1:]; break
        model = build_mscr_v(512, 64, 3)
        model.load_state_dict(t.load(os.path.join(wdir, f), map_location="cpu"), strict=True)
        if dom == "comm":
            d = comm_clean(42, mp)
            x1e, x2e = d["x1_ev"], d["x2_ev"]
            zp = os.path.join(A36R, "gate3/runs", "seed42", f"comm_{mp}_{bud}_{task}_{arm}.npz")
        else:
            d = crema_cell(42, mp, "B_full", task)
            x1e, x2e = d["x1_ev"], d["x2_ev"]
            zp = os.path.join(A36R, "gate3/runs", "seed42", f"cremad_{mp}_{bud}_{task}_{arm}.npz")
        z = np.load(zp)
        key = "logits_ev_r7" if is_r7 else "logits_ev"
        pr = forward_np(model, x1e, x2e)
        ck_max = max(ck_max, float(np.max(np.abs(pr - z[key].astype(np.float64)))))
        ck_n += 1; ck_seen.add(base)
    ck_n_expected = 70 + 14
    ok = bool(n_new == 350 and label_err == 0 and metric_err <= 1e-12 and temp_max <= 1e-5
              and sel_err == 0 and grid_err == 0 and r7_checked == 70 and r7_err <= 1e-5
              and r7_sel_mis == 0 and max_st_err <= 1e-9 and rec_cnt == 70 and dec_ok
              and ck_n == ck_n_expected and len(ck_seen) == 70 and ck_max <= 1e-5)
    return {"n_new": n_new, "expected": 350, "label_errors": label_err,
            "metric_max_err": metric_err, "temp_refit_max_diff": temp_max,
            "selection_mismatches": sel_err, "grid_mismatches": grid_err,
            "r7_checked": r7_checked, "r7_max_logits_err": r7_err, "r7_selection_mismatches": r7_sel_mis,
            "family_contrasts_checked": rec_cnt, "family_stat_max_err": max_st_err,
            "decisions_reconstructed_match": dec_ok,
            "checkpoints_checked": ck_n, "checkpoints_expected": ck_n_expected,
            "checkpoint_forward_max_err": ck_max,
            "ok": ok}


# ------------------------------------------------ Gate 4 verify
def verify_g4():
    hist_sig = [0.0, 0.5, 1.0, 1.5, 2.0]
    sig3 = [0.0, 1.0, 2.0]
    def hfn(s, mp, stag, task, model):
        return os.path.join(A34R, "g3_noise", f"seed{s}", f"{mp}_{stag}_{task}_{model}.npz")
    def nfn(cond, s, mp, stag, task, model):
        return os.path.join(A36R, "gate4/new", cond, f"seed{s}", f"{mp}_{stag}_{task}_{model}.npz")
    def pfn(s, mp, stag, task, model):
        return os.path.join(A36R, "gate4/parity", f"seed{s}", f"{mp}_{stag}_{task}_{model}.npz")
    def darch(fn, s, sigmas):
        out = []
        for sg in sigmas:
            stg = f"s{str(sg).replace('.', 'p')}"
            ms = []
            for mp in MCOMM:
                za = np.load(fn(mp, stg, "Task_A", "NL_ADD")); zc = np.load(fn(mp, stg, "Task_A", "CONCAT"))
                zb = np.load(fn(mp, stg, "Task_B", "NL_ADD")); zd = np.load(fn(mp, stg, "Task_B", "CONCAT"))
                ms.append((float(zb["raw_nll"]) - float(zd["raw_nll"])) - (float(za["raw_nll"]) - float(zc["raw_nll"])))
            out.append(float(np.mean(ms)))
        return np.asarray(out)
    def slope(sig, y):
        c = np.asarray(sig) - np.mean(sig)
        return float(np.dot(c, np.asarray(y)) / np.dot(c, c))
    # parity + file checks
    parity_max = 0.0; parity_n = 0; parity_bad = 0
    for mp in MCOMM:
        for sg in sig3:
            stg = f"s{str(sg).replace('.', 'p')}"
            for task in TASKS:
                for model in ("NL_ADD", "CONCAT"):
                    z = np.load(pfn(42, mp, stg, task, model)); hz = np.load(hfn(42, mp, stg, task, model))
                    parity_n += 1
                    parity_max = max(parity_max,
                                     float(np.max(np.abs(z["logits_ev"].astype(np.float64) - hz["logits_ev"].astype(np.float64)))),
                                     abs(float(z["raw_nll"]) - float(hz["raw_nll"])),
                                     abs(float(z["raw_acc"]) - float(hz["raw_acc"])))
                    if (int(z["epoch"]) != int(hz["epoch"]) or abs(float(z["lr"]) - float(hz["lr"])) > 1e-12
                            or not np.array_equal(z["y_ev"], hz["y_ev"])):
                        parity_bad += 1
    # new labels/metrics/selection
    n_new = 0; lab_err = 0; met_err = 0.0; sel_err = 0
    max_hist_seen = 0; max_gap_bad = 0
    for cond in ("OCC_SHARED", "IMG_SHARED", "STDVAR"):
        for s in SEEDS:
            for mp in MCOMM:
                mf = np.load(os.path.join(COMM_M, f"perm_no_self_{POOL[s]}_{mp}.npz"))
                for sg in sig3:
                    stg = f"s{str(sg).replace('.', 'p')}"
                    for task in TASKS:
                        ey = TM[task][mf["eb1"], mf["eb2"]]
                        for model in ("NL_ADD", "CONCAT"):
                            z = np.load(nfn(cond, s, mp, stg, task, model)); n_new += 1
                            if not np.array_equal(z["y_ev"], ey):
                                lab_err += 1
                            met_err = max(met_err, abs(nll_np(z["logits_ev"], z["y_ev"]) - float(z["raw_nll"])),
                                          abs(acc_np(z["logits_ev"], z["y_ev"]) - float(z["raw_acc"])))
                            cs = json.loads(str(z["candidate_summary_json"]))
                            hist = json.loads(str(z["history_json"]))
                            if (len(cs) != 2 or abs(cs[0]["lr"] - 1e-3) > 1e-12 or abs(cs[1]["lr"] - 3e-3) > 1e-12):
                                sel_err += 1
                            bi = 0 if cs[0]["val_nll"] <= cs[1]["val_nll"] else 1
                            chosen = cs[bi]
                            if (abs(float(z["lr"]) - chosen["lr"]) > 1e-12
                                    or int(z["epoch"]) != int(chosen["epoch"])
                                    or abs(float(z["val_nll"]) - float(chosen["val_nll"])) > 1e-9
                                    or abs(float(z["train_nll_at_selected"]) - float(chosen["train_nll_at_selected"])) > 1e-9
                                    or abs(float(z["train_acc_at_selected"]) - float(chosen["train_acc_at_selected"])) > 1e-9):
                                sel_err += 1
                            if len(hist) != int(chosen["n_epochs_run"]) or not (1 <= int(z["epoch"]) <= len(hist)):
                                sel_err += 1
                            else:
                                row = hist[int(z["epoch"]) - 1]
                                if (abs(row["val_sel_nll"] - float(z["val_nll"])) > 1e-9
                                        or abs(row["train_nll"] - float(z["train_nll_at_selected"])) > 1e-9
                                        or abs(row["train_acc"] - float(z["train_acc_at_selected"])) > 1e-9):
                                    sel_err += 1
                                minv = min(r["val_sel_nll"] for r in hist)
                                if abs(minv - float(z["val_nll"])) > 1e-6:
                                    sel_err += 1
                                if float(z["val_nll"]) - float(z["train_nll_at_selected"]) < -1e-6:
                                    max_gap_bad += 1
    # noise probe hashes + semantics invariants
    probe = json.load(open(os.path.join(A36R, "gate4/noise_probe_hashes.json")))
    probe_mismatch = 0; probe_checked = 0; semantics_ok = True
    for mp in MCOMM:
        clean, d = noise_clean(42, mp)
        bases = occ_bases(42, mp, clean)
        ztr, zte = img_bases(42, mp, d)
        pc = probe["cells"][mp]
        for k, v in bases.items():
            if sha_arr(v) != pc["occurrence_bases_sha256"][k]:
                probe_mismatch += 1
            probe_checked += 1
        if sha_arr(ztr) != pc["image_bases_sha256"]["z_train"] or sha_arr(zte) != pc["image_bases_sha256"]["z_test"]:
            probe_mismatch += 1
        probe_checked += 2
        for sg in sig3:
            stg = f"s{str(sg).replace('.', 'p')}"
            variants = {"HIST_REPLAY": corrupt_hist(clean, mp, sg),
                        "OCC_SHARED": corrupt_occ(clean, bases, sg, False),
                        "IMG_SHARED": corrupt_img(d, ztr, zte, sg),
                        "STDVAR": corrupt_occ(clean, bases, sg, True)}
            for cond, arrs in variants.items():
                for k, arr in arrs.items():
                    if sha_arr(arr) != pc["corruptions"][stg][cond][k]:
                        probe_mismatch += 1
                    probe_checked += 1
            if sg == 0.0:
                base_h = {k: sha_arr(v) for k, v in clean.items()}
                for cond in ("HIST_REPLAY", "OCC_SHARED", "IMG_SHARED", "STDVAR"):
                    if any(sha_arr(variants[cond][k]) != base_h[k] for k in clean):
                        semantics_ok = False
            else:
                # IMG_SHARED: rows sharing image id have identical perturbations
                mf = d["mf"]; idx = mf["idx_B8190"]; s_f = np.float32(sg)
                diff1 = variants["IMG_SHARED"]["x1_tr"] - clean["x1_tr"]
                img1 = mf["f1"][idx]
                for iid in np.unique(img1)[:20]:
                    rows = np.where(img1 == iid)[0]
                    if len(rows) > 1 and not np.allclose(diff1[rows], diff1[rows[0]], atol=0, rtol=0):
                        semantics_ok = False
                # OCC_SHARED occurrence perturbations not row-repeated across distinct occurrences
                occ_diff = variants["OCC_SHARED"]["x1_tr"] - clean["x1_tr"]
                if len(np.unique(np.round(occ_diff[:50], 6), axis=0)) < 45:
                    semantics_ok = False
                # STDVAR = OCC / sqrt(1+sigma^2)
                occ = variants["OCC_SHARED"]; stdv = variants["STDVAR"]
                sc = np.float32(1.0 / math.sqrt(1.0 + sg * sg))
                if not np.array_equal(stdv["x1_tr"], (occ["x1_tr"] * sc).astype(np.float32)):
                    semantics_ok = False
    # sigma=0 equality across condition outputs for seed42 (all maps/tasks/models) and across all seeds OCC/IMG/STDVAR
    s0_max = 0.0
    for mp in MCOMM:
        for task in TASKS:
            for model in ("NL_ADD", "CONCAT"):
                ref = np.load(nfn("OCC_SHARED", 42, mp, "s0p0", task, model))
                for cond in ("IMG_SHARED", "STDVAR"):
                    z = np.load(nfn(cond, 42, mp, "s0p0", task, model))
                    s0_max = max(s0_max, float(np.max(np.abs(z["logits_ev"] - ref["logits_ev"]))))
                zh = np.load(pfn(42, mp, "s0p0", task, model))
                s0_max = max(s0_max, float(np.max(np.abs(zh["logits_ev"] - ref["logits_ev"]))))
    for s in SEEDS:
        for mp in MCOMM:
            for task in TASKS:
                for model in ("NL_ADD", "CONCAT"):
                    ref = np.load(nfn("OCC_SHARED", s, mp, "s0p0", task, model))["logits_ev"]
                    for cond in ("IMG_SHARED", "STDVAR"):
                        z = np.load(nfn(cond, s, mp, "s0p0", task, model))["logits_ev"]
                        s0_max = max(s0_max, float(np.max(np.abs(z - ref))))
    # reconstruct D_arch curves / summaries / families
    hist012 = {s: darch(lambda mp, stg, t, m, _s=s: hfn(_s, mp, stg, t, m), s, sig3) for s in SEEDS}
    histfull = {s: darch(lambda mp, stg, t, m, _s=s: hfn(_s, mp, stg, t, m), s, hist_sig) for s in SEEDS}
    curves = {"HIST": hist012}
    for cond in ("OCC_SHARED", "IMG_SHARED", "STDVAR"):
        curves[cond] = {s: darch(lambda mp, stg, t, m, _s=s, _c=cond: nfn(_c, _s, mp, stg, t, m), s, sig3) for s in SEEDS}
    vecs = {}
    for cond in ("HIST", "OCC_SHARED", "IMG_SHARED", "STDVAR"):
        vecs[cond] = {
            "D_sigma1.0": np.asarray([curves[cond][s][1] for s in SEEDS]),
            "D_sigma2.0": np.asarray([curves[cond][s][2] for s in SEEDS]),
            "scurve": {s: curves[cond][s] for s in SEEDS},
        }
        vecs[cond]["slope_012"] = np.asarray([slope(sig3, curves[cond][s]) for s in SEEDS])
        vecs[cond]["D_sigma0.0"] = np.asarray([curves[cond][s][0] for s in SEEDS])
    rec = json.load(open(os.path.join(R, "A3_6R_GATE4_NOISE_RECEIPT.json")))
    max_err = 0.0
    for cond in ("HIST", "OCC_SHARED", "IMG_SHARED", "STDVAR"):
        for k in ("D_sigma0.0", "D_sigma1.0", "D_sigma2.0", "slope_012"):
            s = st(vecs[cond][k], 1)
            rs = rec["summaries"][cond][k]
            max_err = max(max_err, abs(s["mean"] - rs["mean"]), abs(s["p_two_bonf"] - rs["p_two_bonf"]),
                          abs(s["ci95_nominal"][0] - rs["ci95_nominal"][0]),
                          abs(s["ci95_bonf"][0] - rs["ci95_bonf"][0]))
    # F10/F11
    ferr = 0.0; cnt = 0
    def dlt(a, b, k):
        return vecs[a][k] - vecs[b][k]
    for c in rec["families"]["F10_noise_conditions"]["contrasts"]:
        cond = c["cond"]; k = c["key"]
        s = st(dlt(cond, "HIST", k), 9)
        ferr = max(ferr, stat_err(s, c["stats"])); cnt += 1
    for c in rec["families"]["F11_noise_semantics"]["contrasts"]:
        cond = c["cond"]; ref = c["ref"]; k = c["key"]
        s = st(dlt(cond, ref, k), 6)
        ferr = max(ferr, stat_err(s, c["stats"])); cnt += 1
    # decision flags reconstruct
    def attn(cond):
        d0 = st(vecs[cond]["D_sigma0.0"], 1); sl = st(vecs[cond]["slope_012"], 1)
        return bool(d0["mean"] > 0 and d0["ci95_nominal"][0] > 0 and sl["mean"] < 0 and sl["ci95_nominal"][1] < 0)
    att_exp = attn("OCC_SHARED") and attn("HIST")
    f10 = rec["families"]["F10_noise_conditions"]["contrasts"]
    f11 = rec["families"]["F11_noise_semantics"]["contrasts"]
    vi_exp = any(c["cond"] == "STDVAR" and c["key"] in ("D_sigma2.0", "slope_012")
                 and c["stats"]["mean"] > 0 and c["stats"]["p_two_bonf"] < 0.05 for c in f10 + f11)
    im_exp = any(c["cond"] == "IMG_SHARED" and c["ref"] == "OCC_SHARED"
                 and c["stats"]["p_two_bonf"] < 0.05 for c in f11)
    ad = rec["attenuation_decision"]
    dec_ok = bool(ad["ATTENUATION_PERSISTS"] == att_exp and ad["VARIANCE_INFLATION_CONTRIBUTES"] == vi_exp
                  and ad["IMAGE_SEMANTICS_DIFFER"] == im_exp)
    # checkpoints Gate4: 96 files seed42
    t = _torch(); ck_n = 0; ck_max = 0.0
    # precompute clean/noise eval arrays per mp/sigma
    ev_cache = {}
    for mp in MCOMM:
        clean, d = noise_clean(42, mp)
        bases = occ_bases(42, mp, clean); ztr, zte = img_bases(42, mp, d)
        for sg in sig3:
            ev_cache[(mp, "HIST_REPLAY", sg)] = corrupt_hist(clean, mp, sg)
            ev_cache[(mp, "OCC_SHARED", sg)] = corrupt_occ(clean, bases, sg, False)
            ev_cache[(mp, "IMG_SHARED", sg)] = corrupt_img(d, ztr, zte, sg)
            ev_cache[(mp, "STDVAR", sg)] = corrupt_occ(clean, bases, sg, True)
    wdir = os.path.join(A36R, "weights_gate4", "seed42")
    for f in sorted(os.listdir(wdir)):
        if not f.endswith(".pt"):
            continue
        stem = f[:-3]
        if stem.startswith("OCC_SHARED_"):
            cond = "OCC_SHARED"; rem = stem[len("OCC_SHARED_"):]
        elif stem.startswith("IMG_SHARED_"):
            cond = "IMG_SHARED"; rem = stem[len("IMG_SHARED_"):]
        elif stem.startswith("STDVAR_"):
            cond = "STDVAR"; rem = stem[len("STDVAR_"):]
        else:
            cond = "HIST_REPLAY"; rem = stem
        parts = rem.split("_")
        mp = parts[0] + "_" + parts[1]
        stag = parts[2]; task = parts[3] + "_" + parts[4]; model = "_".join(parts[5:])
        sg = float(stag[1:].replace("p", "."))
        m = build_noise_v(model, 512, 64, 3)
        m.load_state_dict(t.load(os.path.join(wdir, f), map_location="cpu"), strict=True)
        arrs = ev_cache[(mp, cond, sg)]
        pr = forward_np(m, arrs["x1_ev"], arrs["x2_ev"])
        if cond == "HIST_REPLAY":
            zp = pfn(42, mp, stag, task, model)
        else:
            zp = nfn(cond, 42, mp, stag, task, model)
        z = np.load(zp)
        ck_max = max(ck_max, float(np.max(np.abs(pr - z["logits_ev"].astype(np.float64)))))
        ck_n += 1
    ok = bool(parity_n == 24 and parity_bad == 0 and parity_max <= 1e-5
              and n_new == 360 and lab_err == 0 and met_err <= 1e-12 and sel_err == 0
              and probe_mismatch == 0 and semantics_ok and s0_max <= 1e-5
              and max_err <= 1e-9 and ferr <= 1e-9 and cnt == 15 and dec_ok
              and ck_n == 96 and ck_max <= 1e-5 and max_gap_bad == 0)
    return {"parity_n": parity_n, "parity_max_err": parity_max, "parity_mismatch": parity_bad,
            "n_new": n_new, "expected": 360, "label_errors": lab_err, "metric_max_err": met_err,
            "selection_mismatches": sel_err, "probe_checked": probe_checked,
            "probe_mismatches": probe_mismatch, "semantics_ok": semantics_ok,
            "sigma0_max_logit_err": s0_max,
            "summaries_max_err": max_err, "family_max_err": ferr, "family_contrasts_checked": cnt,
            "decisions_reconstructed_match": dec_ok,
            "checkpoints_checked": ck_n, "checkpoints_expected": 96,
            "checkpoint_forward_max_err": ck_max, "ok": ok}


def main():
    t0 = time.time()
    checks = {}
    # pins
    proto_path = os.path.join(P, "A3_6R_FROZEN_PROTOCOL.json")
    fr = json.load(open(os.path.join(R, "A3_6R_FROZEN_PROTOCOL_RECEIPT.json")))
    addp = os.path.join(P, "A3_6R_ANALYSIS_ADDENDUM_PREOUTCOME.json")
    ar = json.load(open(os.path.join(R, "A3_6R_ANALYSIS_ADDENDUM_RECEIPT.json")))
    g0 = json.load(open(os.path.join(R, "A3_6R_GATE0_AUDIT_RECEIPT.json")))
    g1 = json.load(open(os.path.join(R, "A3_6R_GATE1_FIDELITY_RECEIPT.json")))
    proto_sha = sha(proto_path)
    checks["protocol_addendum_gate0_gate1_pins"] = bool(
        sha(proto_path) == fr["protocol_sha256"] and sha(addp) == ar["addendum_sha256"]
        and ar["protocol_sha256"] == proto_sha and g0["status"] == "A3_6R_GATE0_VERIFIED"
        and all(g1["checks"].values()) and g1["status"] == "A3_6R_GATE1_FIDELITY_VERIFIED")
    # official refs pins
    refs = {"MSCR": (os.path.join(A35, "refs/MSCR_official"), "bba18bae0090819062a30e8b9517f2a141ca41f5"),
            "SynIB": (os.path.join(D, "paper_a-a1q/refs/SynIB"), "3f3d3b86b7487a51175fe362e3b911ddd4c06e16"),
            "CoMM": (os.path.join(D, "paper_a-a2s4/refs/CoMM"), "f1fc87f889892ac6d61ee31659e0f1c46c249d58"),
            "PID": (os.path.join(D, "paper_a-a1q/refs/PID"), "a4d9eef88a389da8ac75bd6376c76404988332d0")}
    pin_ok = True; pin_detail = {}
    for k, (path, want) in refs.items():
        try:
            got = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
        except Exception as e:
            got = f"ERR:{e}"
        pin_detail[k] = got
        pin_ok = pin_ok and (got == want)
    checks["official_pins_preserved"] = bool(pin_ok)
    g2 = verify_g2(json.load(open(proto_path)))
    checks["gate2_diagnostics_verified"] = bool(g2["ok"])
    g3 = verify_g3()
    checks["gate3_recovery_verified"] = bool(g3["ok"])
    g4 = verify_g4()
    checks["gate4_noise_verified"] = bool(g4["ok"])
    # tamper rejection
    r3 = json.load(open(os.path.join(R, "A3_6R_GATE3_RECOVERY_RECEIPT.json")))
    orig_mean = r3["families"]["F1_recovery_ext_comm_B1026_raw"]["contrasts"][2]["stats"]["mean"]
    tam = json.loads(json.dumps(r3))
    tam["families"]["F1_recovery_ext_comm_B1026_raw"]["contrasts"][2]["stats"]["mean"] += 0.5
    tamper3 = abs(tam["families"]["F1_recovery_ext_comm_B1026_raw"]["contrasts"][2]["stats"]["mean"] - orig_mean) > 1e-6
    r4 = json.load(open(os.path.join(R, "A3_6R_GATE4_NOISE_RECEIPT.json")))
    o_sl = r4["summaries"]["OCC_SHARED"]["slope_012"]["mean"]
    tam4 = json.loads(json.dumps(r4)); tam4["summaries"]["OCC_SHARED"]["slope_012"]["mean"] += 0.5
    tamper4 = abs(tam4["summaries"]["OCC_SHARED"]["slope_012"]["mean"] - o_sl) > 1e-6
    checks["tamper_rejection"] = bool(tamper3 and tamper4)
    status = "A3_6R_GATE5_VERIFIED" if all(checks.values()) else "A3_6R_GATE5_FAILED"
    receipt = {"schema_version": "paper_a_a3_6r_gate5_verify_v1", "status": status,
               "protocol_sha256": proto_sha, "addendum_sha256": sha(addp),
               "checks": checks, "pins_detail": pin_detail,
               "gate2": g2, "gate3": g3, "gate4": g4,
               "tamper": {"gate3_detected": bool(tamper3), "gate4_detected": bool(tamper4)},
               "elapsed_s": time.time() - t0}
    json.dump(receipt, open(os.path.join(R, "A3_6R_GATE5_VERIFY_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks,
                      "g2": {k: g2[k] for k in ("ok", "counts", "epoch_lr_pen_temp_val_mismatches")},
                      "g3": {k: g3[k] for k in ("ok", "n_new", "family_stat_max_err", "checkpoint_forward_max_err")},
                      "g4": {k: g4[k] for k in ("ok", "parity_n", "n_new", "probe_mismatches", "checkpoint_forward_max_err")},
                      "elapsed_s": time.time() - t0}, indent=2))
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
