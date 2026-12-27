"""A3-6R shared data/metrics helpers (identical data contract to A3-5/A3-4)."""
from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
A35_STAGE = os.path.join(DATA_ROOT, "paper_a-a3_5")
A34R_STAGE = os.path.join(DATA_ROOT, "paper_a-a3_4r")
A36R_STAGE = os.path.join(DATA_ROOT, "paper_a-a3_6r")
COMM_FEAT = os.path.join(DATA_ROOT, "paper_a-a2s4/features")
COMM_MAN = os.path.join(DATA_ROOT, "paper_a-a3_2r/manifests")
CREMAD_MAN = os.path.join(DATA_ROOT, "paper_a-a3_4/manifests")
CREMAD_FEAT = os.path.join(DATA_ROOT, "paper_a-a1e1a/features/features_v1")
CREMAD_META = os.path.join(DATA_ROOT, "paper_a-a1e0/derived/authorized_development_metadata_private_v1.csv")
CREMAD_PR = os.path.join(DATA_ROOT, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")
SEEDS = [42, 1027, 3407, 67, 666]
POOL_MAP = {42: "seed42", 1027: "seed1042", 3407: "seed2042", 67: "seed3042", 666: "seed4042"}
MAPPINGS_COMM = ("M0_contig", "M1_strided")
MAPPINGS_CREMAD = ("G0_valence_arousal", "G1_approach_withdraw", "G2_valence_split_alt")
TASKS = ("Task_A", "Task_B")
TASK_MATS = {"Task_A": np.asarray([[2, 2, 1], [2, 1, 0], [1, 0, 0]], dtype=np.int64),
             "Task_B": np.asarray([[2, 2, 1], [2, 1, 0], [0, 0, 1]], dtype=np.int64)}


def eval_metrics_np(logits: np.ndarray, y: np.ndarray) -> dict[str, float]:
    lse = logsumexp(logits, axis=1)
    nll = float(np.mean(lse - logits[np.arange(len(y)), y]))
    pred = np.argmax(logits, axis=1)
    acc = float(np.mean(pred == y))
    f1s = []
    for k in range(3):
        tp = float(np.sum((pred == k) & (y == k))); fp = float(np.sum((pred == k) & (y != k)))
        fn = float(np.sum((pred != k) & (y == k))); d = 2 * tp + fp + fn
        f1s.append(2 * tp / d if d > 0 else 0.0)
    probs = np.exp(logits - lse[:, None]); conf = np.max(probs, axis=1); corr = (pred == y).astype(float)
    ece = 0.0; bins = np.linspace(0, 1, 11)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= b0) & (conf <= b1)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(corr[m])) - float(np.mean(conf[m])))
    return {"nll": nll, "acc": acc, "macro_f1": float(np.mean(f1s)), "ece": ece,
            "logit_norm": float(np.mean(np.linalg.norm(logits, axis=1))), "mean_conf": float(np.mean(conf))}


def fit_temperature(logits_cal: np.ndarray, y_cal: np.ndarray) -> float:
    def obj(log_t: float) -> float:
        tv = math.exp(log_t); ls = logits_cal / tv
        return float(np.mean(logsumexp(ls, axis=1) - ls[np.arange(len(y_cal)), y_cal]))
    res = minimize_scalar(obj, bounds=(-2.0, 3.0), method="bounded", options={"xatol": 1e-10})
    return float(math.exp(float(res.x)))


def comm_val_partition(mf, seed: int, mapping: str):
    v1, v2 = mf["v1"], mf["v2"]
    u_all = sorted(set(v1.tolist()) | set(v2.tolist()))
    rng = np.random.default_rng(20263499 + seed * 31 + (0 if mapping == "M0_contig" else 777))
    perm = rng.permutation(u_all); half = len(perm) // 2
    sel = set(perm[:half].tolist()); cal = set(perm[half:].tolist())
    vs = np.asarray([i for i in range(len(v1)) if int(v1[i]) in sel and int(v2[i]) in sel], dtype=np.int64)
    vc = np.asarray([i for i in range(len(v1)) if int(v1[i]) in cal and int(v2[i]) in cal], dtype=np.int64)
    return vs, vc


def load_cremad_pools():
    clip_emo = {}
    with open(CREMAD_META, "r", encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            clip_emo[r["clip"]] = int(r["original_emotion"])
    pr = json.load(open(CREMAD_PR, "r", encoding="utf-8"))
    by_role = defaultdict(list)
    for r in pr["rows"]:
        by_role[str(r["role"])].append(r)
    pools = {}
    for rn in ("source_train", "source_select", "source_assess", "development_assess"):
        by_role[rn].sort(key=lambda x: int(x["row_index_in_role"]))
        af = np.load(os.path.join(CREMAD_FEAT, f"audio/{rn}_features.npy"))
        vf = np.load(os.path.join(CREMAD_FEAT, f"video/{rn}_features.npy"))
        a_idx, v_idx = {}, {}
        for i, r in enumerate(by_role[rn]):
            a_idx.setdefault(str(r["audio_source_clip_id"]), (i, str(r["audio_speaker_id"]), clip_emo[str(r["audio_source_clip_id"])]))
            v_idx.setdefault(str(r["video_clip_id"]), (i, str(r["video_speaker_id"]), clip_emo[str(r["video_clip_id"])]))
        ac = sorted(a_idx.keys()); vc = sorted(v_idx.keys())
        pools[rn] = {
            "a_feat": af[[a_idx[c][0] for c in ac]].astype(np.float32),
            "a_spk": np.asarray([a_idx[c][1] for c in ac]),
            "a_emo": np.asarray([a_idx[c][2] for c in ac], dtype=np.int64),
            "v_feat": vf[[v_idx[c][0] for c in vc]].astype(np.float32),
            "v_spk": np.asarray([v_idx[c][1] for c in vc]),
            "v_emo": np.asarray([v_idx[c][2] for c in vc], dtype=np.int64),
            "a_clips": ac, "v_clips": vc,
        }
    return pools


_CREMA_CACHE = None


def get_crema_cell_arrays(seed: int, mapping: str, budget: str, task: str):
    global _CREMA_CACHE
    if _CREMA_CACHE is None:
        pools = load_cremad_pools()
        mu_a = pools["source_train"]["a_feat"].mean(axis=0, keepdims=True)
        sd_a = np.maximum(pools["source_train"]["a_feat"].std(axis=0, keepdims=True), 1e-6)
        mu_v = pools["source_train"]["v_feat"].mean(axis=0, keepdims=True)
        sd_v = np.maximum(pools["source_train"]["v_feat"].std(axis=0, keepdims=True), 1e-6)
        ZA = {rn: ((pools[rn]["a_feat"] - mu_a) / sd_a).astype(np.float32) for rn in pools}
        ZV = {rn: ((pools[rn]["v_feat"] - mu_v) / sd_v).astype(np.float32) for rn in pools}
        _CREMA_CACHE = (ZA, ZV)
    ZA, ZV = _CREMA_CACHE
    mf = np.load(os.path.join(CREMAD_MAN, f"seed{seed}_{mapping}.npz"))
    tm = TASK_MATS[task]
    return {
        "x1_tr": ZA["source_train"][mf["tr_a"]], "x2_tr": ZV["source_train"][mf["tr_v"]],
        "y_tr": tm[mf["tr_ab"], mf["tr_vb"]],
        "x1_vs": ZA["source_select"][mf["va_a"]], "x2_vs": ZV["source_select"][mf["va_v"]],
        "y_vs": tm[mf["va_ab"], mf["va_vb"]],
        "x1_vc": ZA["source_assess"][mf["ca_a"]], "x2_vc": ZV["source_assess"][mf["ca_v"]],
        "y_vc": tm[mf["ca_ab"], mf["ca_vb"]],
        "x1_ev": ZA["development_assess"][mf["ev_a"]], "x2_ev": ZV["development_assess"][mf["ev_v"]],
        "y_ev": tm[mf["ev_ab"], mf["ev_vb"]],
        "ev_sp": mf["ev_sp"],
    }


def get_comm_cell_arrays(seed: int, mapping: str, budget: str, task: str):
    pool = POOL_MAP[seed]
    feat = np.load(os.path.join(COMM_FEAT, pool, "resnet18_imagenet1k_v1_pooled_features.npz"))
    tr_x = feat["train_features"].astype(np.float32); te_x = feat["test_features"].astype(np.float32)
    mf = np.load(os.path.join(COMM_MAN, f"perm_no_self_{pool}_{mapping}.npz"))
    sp = np.load(os.path.join(A35_STAGE, "prepared", f"comm_seed{seed}_{mapping}.npz"))
    vs_idx, vc_idx = sp["vs_idx"], sp["vc_idx"]
    fit_imgs = mf["fit_imgs"]
    mu = tr_x[fit_imgs].mean(axis=0, keepdims=True)
    sd = np.maximum(tr_x[fit_imgs].std(axis=0, keepdims=True), 1e-6)
    Ztr = ((tr_x - mu) / sd).astype(np.float32); Zev = ((te_x - mu) / sd).astype(np.float32)
    idx = mf[f"idx_{budget}"]; tm = TASK_MATS[task]
    return {
        "x1_tr": Ztr[mf["f1"][idx]], "x2_tr": Ztr[mf["f2"][idx]],
        "y_tr": tm[mf["fb1"][idx], mf["fb2"][idx]],
        "x1_vs": Ztr[mf["v1"][vs_idx]], "x2_vs": Ztr[mf["v2"][vs_idx]],
        "y_vs": tm[mf["vb1"][vs_idx], mf["vb2"][vs_idx]],
        "x1_vc": Ztr[mf["v1"][vc_idx]], "x2_vc": Ztr[mf["v2"][vc_idx]],
        "y_vc": tm[mf["vb1"][vc_idx], mf["vb2"][vc_idx]],
        "x1_ev": Zev[mf["e1"]], "x2_ev": Zev[mf["e2"]],
        "y_ev": tm[mf["eb1"], mf["eb2"]],
        "ev_sp": None,
    }


def get_cell_arrays(seed: int, dom: str, mapping: str, budget: str, task: str):
    if dom == "comm":
        return get_comm_cell_arrays(seed, mapping, budget, task)
    return get_crema_cell_arrays(seed, mapping, budget, task)


def save_npz_atomic(path: str, data: dict[str, Any]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **data)
    os.replace(tmp, path)
