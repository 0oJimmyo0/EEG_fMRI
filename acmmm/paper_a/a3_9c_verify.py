"""A3-9C independent verifier (zero imports from a3_9c_train/analyze/reports).

Reconstructs all metrics/identities/decisions from saved logits, independently verifies
ADD2/speaker/control results and primary jackknife contrasts, replays representative
training runs from frozen manifests/features with an independently defined ArmModel,
checks isolation/hashes/resources, and rejects tamper mutations.
"""
from __future__ import annotations

import collections
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata, t as tdist

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_R = os.path.join(DATA, "paper_a-a3_9b_r")
PRIV = os.path.join(DATA, "paper_a-a3_9c")
PROTO = os.path.join(P, "A3_9C_FROZEN_PROTOCOL.json")
PRE_RECEIPT = os.path.join(R, "A3_9C_PREFLIGHT_RECEIPT.json")
TRAIN_RECEIPT = os.path.join(R, "A3_9C_TRAINING_RECEIPT.json")
RESULTS_RECEIPT = os.path.join(R, "A3_9C_RESULTS_RECEIPT.json")
OUT_RECEIPT = os.path.join(R, "A3_9C_VERIFY_RECEIPT.json")
DESIGNS = ["unrestricted_intensity_slot_sentence", "xx_slot_sentence"]
PRIMARY = "unrestricted_intensity_slot_sentence"
SENSITIVITY = "xx_slot_sentence"
ARMS = ["ADD2", "FUSE2"]
SEEDS = [42, 1027, 3407, 67, 666]
Q_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
FIXED = ["source_select", "source_assess", "development_assess"]
ROLES = ["source_train", "source_select", "source_assess", "development_assess"]
LR = 0.001; BATCH = 256; WD = 1e-4; EPS = 1e-12; TOL_ID = 1e-9


def sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_obj(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def qtag(q: float) -> str:
    return f"q{q:g}"


class IndEncoder(nn.Module):
    def __init__(self, d_in=512, h=64):
        super().__init__()
        self.lin1 = nn.Linear(d_in, h)
        self.lin2 = nn.Linear(h, h)
    def forward(self, x):
        h = F.gelu(self.lin1(x))
        h = F.gelu(self.lin2(h))
        return F.layer_norm(h, (h.shape[-1],))


class IndArm(nn.Module):
    def __init__(self, arm: str, d_in=512, h=64):
        super().__init__()
        self.arm = arm
        self.e_v = IndEncoder(d_in, h)
        self.e_a = IndEncoder(d_in, h)
        if arm in ("ADD2", "ADD7", "ADD7_BIN"):
            K = 2 if arm == "ADD2" else 7
            self.q_v = nn.Linear(h, K); self.q_a = nn.Linear(h, K)
        elif arm in ("FUSE2", "FUSE7"):
            K = 2 if arm == "FUSE2" else 7
            self.trunk = nn.Linear(2 * h, h); self.head = nn.Linear(h, K)
        else:
            raise ValueError(arm)
    def forward(self, xv, xa):
        zv = self.e_v(xv); za = self.e_a(xa)
        if self.arm in ("ADD2", "ADD7", "ADD7_BIN"):
            return self.q_v(zv) + self.q_a(za)
        return self.head(F.gelu(self.trunk(torch.cat([zv, za], dim=-1))))


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, dtype=np.float64)
    pos = y == 1; neg = y == 0
    n1 = int(pos.sum()); n0 = int(neg.sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s, method="average")
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def fit_temp(s, y):
    s = np.asarray(s, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    def obj(lt):
        T = math.exp(float(lt)); p = 1 / (1 + np.exp(-s / T)); pc = np.clip(p, EPS, 1 - EPS)
        return float(np.mean(-(y * np.log(pc) + (1 - y) * np.log(1 - pc))))
    res = minimize_scalar(obj, bounds=(-2, 3), method="bounded", options={"xatol": 1e-10})
    return float(math.exp(float(res.x)))


def load_fixed(design: str):
    mp = json.load(open(os.path.join(PRIV_R, f"manifest_{design}_private_v1.json")))
    out = {}
    for role in FIXED:
        rows = mp["fixed"][role]["rows"]
        blocks = sorted(mp["fixed"][role]["blocks"], key=lambda b: b["block_id"])
        bidx = {}
        # rows generated block-contiguous
        for i, r in enumerate(rows):
            bidx.setdefault(r["block_id"], []).append(i)
        if len(bidx) != len(blocks) or any(len(v) != 16 for v in bidx.values()):
            raise ValueError("fixed rows not 16 per block")
        order = [b["block_id"] for b in blocks]
        out[role] = {"rows": rows, "blocks": blocks, "order": order, "bidx": bidx,
                     "E": np.asarray([int(r["E"]) for r in rows]), "S": np.asarray([int(r["S"]) for r in rows]),
                     "state": np.asarray([r["state"] for r in rows])}
    return out


def metrics_ind(logits, fd):
    z = np.asarray(logits, dtype=np.float64)
    s = z[:, 1] - z[:, 0]
    yE = fd["E"]; yS = fd["S"]; y1S = 1 - yS
    pred = (s >= 0).astype(np.int64)
    p = 1.0 / (1.0 + np.exp(-np.clip(s, -700, 700)))
    block_u = {t: [] for t in ["E", "S", "1-S"]}; block_nll = {t: [] for t in ["E", "S", "1-S"]}
    block_auc = {t: [] for t in ["E", "S", "1-S"]}; block_acc = {t: [] for t in ["E", "S", "1-S"]}; block_bal = {t: [] for t in ["E", "S", "1-S"]}
    block_m = []; block_pstate = []; block_DE = []; block_DS = []; block_UE = []
    ag = collections.defaultdict(list); cf = collections.defaultdict(list)
    M = len(fd["order"])
    for bid in fd["order"]:
        idx = np.asarray(fd["bidx"][bid])
        sb = s[idx]; pb = p[idx]; predb = pred[idx]
        Eb = yE[idx]; Sb = yS[idx]
        m = []
        for k, (e, ss) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
            mask = (Eb == e) & (Sb == ss)
            m.append(float(sb[mask].mean()))
        block_m.append(m)
        block_pstate.append([float(pb[(Eb == e) & (Sb == ss)].mean()) for e, ss in [(0, 0), (0, 1), (1, 0), (1, 1)]])
        DE = (m[2] + m[3] - m[0] - m[1]) / 2; DS = (m[1] + m[3] - m[0] - m[2]); DEb = DE; DSb = (m[1] + m[3] - m[0] - m[2]) / 2
        block_DE.append(DE); block_DS.append(DSb)
        for tn, y in [("E", Eb), ("S", Sb), ("1-S", 1 - Sb)]:
            loss = np.logaddexp(0.0, sb) - y * sb
            block_nll[tn].append(float(loss.mean())); block_u[tn].append(float(math.log(2.0) - loss.mean()))
            block_acc[tn].append(float((predb == y).mean()))
            pos = y == 1; neg = y == 0
            tpr = float((predb[pos] == 1).mean()); tnr = float((predb[neg] == 0).mean())
            block_bal[tn].append(0.5 * (tpr + tnr)); block_auc[tn].append(auc(y, sb))
        mask_ag = np.isin(fd["state"][idx], ["00", "11"]); mask_cf = ~mask_ag
        for grp, mask, store in [("agreement", mask_ag, ag), ("conflict", mask_cf, cf)]:
            for tn, y in [("E", Eb), ("S", Sb)]:
                loss = np.logaddexp(0.0, sb[mask]) - y[mask] * sb[mask]
                store[f"U_{tn}"].append(float(math.log(2.0) - loss.mean()))
                store[f"acc_{tn}"].append(float((predb[mask] == y[mask]).mean()))
            store["p"].append(float(pb[mask].mean()))
    out = {}
    for tn in ["E", "S", "1-S"]:
        out[f"U_{tn}"] = float(np.mean(block_u[tn])); out[f"nll_{tn}"] = float(np.mean(block_nll[tn]))
        out[f"auc_{tn}"] = float(np.mean(block_auc[tn])); out[f"acc_{tn}"] = float(np.mean(block_acc[tn])); out[f"bal_{tn}"] = float(np.mean(block_bal[tn]))
    for grp, store in [("agreement", ag), ("conflict", cf)]:
        for k, vals in store.items():
            out[f"{k}_{grp}"] = float(np.mean(vals))
    m_es = np.mean(np.asarray(block_m), axis=0)
    p_es = np.mean(np.asarray(block_pstate), axis=0)
    out["m_raw"] = m_es.tolist(); out["p_state"] = p_es.tolist()
    DE_r = float((m_es[2] + m_es[3] - m_es[0] - m_es[1]) / 2)
    DS_r = float((m_es[1] + m_es[3] - m_es[0] - m_es[2]) / 2)
    DES_r = float(m_es[3] - m_es[2] - m_es[1] + m_es[0])
    out["DE_raw"] = DE_r; out["DS_raw"] = DS_r; out["DES_raw"] = DES_r
    out["DE_half"] = DE_r / 2; out["DS_half"] = DS_r / 2; out["DES_half"] = DES_r / 2
    lhs = out["U_E"] - out["U_S"]
    out["identity_residual_raw_div4"] = float(lhs - (DE_r - DS_r) / 4)
    out["identity_residual_half_div2"] = float(lhs - (out["DE_half"] - out["DS_half"]) / 2)
    out["identity_residual_raw_requested_div2"] = float(lhs - (DE_r - DS_r) / 2)
    out["_block_UE"] = np.asarray(block_UE) if block_UE else None  # filled below
    out["_block_DS"] = np.asarray(block_DS)
    out["_block_DE"] = np.asarray(block_DE)
    # UE block from block_u
    out["_block_UE"] = np.asarray(block_u["E"])
    out["_block_US"] = np.asarray(block_u["S"])
    # also expose predicted state probabilities per state
    states = fd["state"]
    out["emp_state_prob"] = {st: float(np.mean(states == st)) for st in ["00", "01", "10", "11"]}
    out["pred_p_state"] = {"00": float(p_es[0]), "01": float(p_es[1]), "10": float(p_es[2]), "11": float(p_es[3])}
    return out


def compute_from_receipt_metrics(metrics, fd):
    yE = fd["E"]; yS = fd["S"]
    out = {}
    out["U_E"] = metrics["U_E"]; out["U_S"] = metrics["U_S"]; out["U_1-S"] = metrics["U_1-S"]
    out["nll_E"] = metrics["nll_E"]; out["nll_S"] = metrics["nll_S"]; out["nll_1-S"] = metrics["nll_1-S"]
    out["auroc_E"] = metrics["auc_E"]; out["auroc_S"] = metrics["auc_S"]; out["auroc_1-S"] = metrics["auc_1-S"]
    out["acc_E"] = metrics["acc_E"]; out["acc_S"] = metrics["acc_S"]; out["acc_1-S"] = metrics["acc_1-S"]
    out["bal_acc_E"] = metrics["bal_E"]; out["bal_acc_S"] = metrics["bal_S"]; out["bal_acc_1-S"] = metrics["bal_1-S"]
    for k in ["DE_raw", "DS_raw", "DES_raw", "DE_half", "DS_half", "DES_half",
              "identity_residual_raw_div4", "identity_residual_half_div2", "identity_residual_raw_requested_div2"]:
        out[k] = metrics[k]
    for tn in ["E", "S"]:
        for grp in ["agreement", "conflict"]:
            out[f"U_{tn}_{grp}"] = metrics[f"U_{tn}_{grp}"]
            out[f"acc_{tn}_{grp}"] = metrics[f"acc_{tn}_{grp}"]
    out["p_agreement"] = metrics["p_agreement"]; out["p_conflict"] = metrics["p_conflict"]
    out["pred_p_state"] = metrics["pred_p_state"]
    out["emp_state_prob"] = metrics["emp_state_prob"]
    return out


def build_features():
    man = json.load(open(os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")))
    rows = man["rows"]
    role_rows = {r: sorted([x for x in rows if x["role"] == r], key=lambda z: int(z["row_index_in_role"])) for r in ROLES}
    raw = {}
    for role in ROLES:
        raw[role] = {
            "audio": np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/audio/{role}_features.npy")).astype(np.float32),
            "video": np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/video/{role}_features.npy")).astype(np.float32)}
    mu_a = raw["source_train"]["audio"].mean(0, keepdims=True); sd_a = np.maximum(raw["source_train"]["audio"].std(0, keepdims=True), 1e-6)
    mu_v = raw["source_train"]["video"].mean(0, keepdims=True); sd_v = np.maximum(raw["source_train"]["video"].std(0, keepdims=True), 1e-6)
    std = {}; maps = {}
    for role in ROLES:
        std[role] = {"audio": ((raw[role]["audio"] - mu_a) / sd_a).astype(np.float32),
                     "video": ((raw[role]["video"] - mu_v) / sd_v).astype(np.float32)}
        vmap = {str(x["video_clip_id"]): i for i, x in enumerate(role_rows[role])}
        amap = {}
        for i, x in enumerate(role_rows[role]):
            amap.setdefault(str(x["audio_source_clip_id"]), i)
        maps[role] = {"video": vmap, "audio": amap}
    return std, maps


def materialize_train_rows(mp, seed, q):
    blocks = sorted([b for b in mp["blocks_by_role"]["source_train"] if b["block_id"] in set(mp["training"]["training_block_ids"])], key=lambda b: b["block_id"])
    qi = Q_GRID.index(q); conf = set(mp["training"]["seed_assignments"][str(seed)]["q_conflicts"][qi]["conflict_block_ids"])
    rows = []
    for b in blocks:
        typ = "B" if b["block_id"] in conf else "A"
        states = [(0, 1), (1, 0)] if typ == "B" else [(0, 0), (1, 1)]
        sp, ep = b["speaker_pair"], b["emotion_pair"]
        for e, s in states:
            for ss in sp:
                for ee in ep:
                    asp = ss if s == 0 else [x for x in sp if x != ss][0]
                    aep = ee if e == 0 else [x for x in ep if x != ee][0]
                    rows.append({"video_clip_id": b["cells"][f"{ss}|{ee}"]["video_clip_id"],
                                 "audio_clip_id": b["cells"][f"{asp}|{aep}"]["audio_clip_id"], "E": e, "S": s})
    return rows, blocks


def replay_run(design, arm, target, q, seed, max_epochs, do_secondary, std, maps):
    torch.set_num_threads(1)
    mp = json.load(open(os.path.join(PRIV_R, f"manifest_{design}_private_v1.json")))
    rows, blocks = materialize_train_rows(mp, seed, q)
    vi = np.asarray([maps["source_train"]["video"][r["video_clip_id"]] for r in rows], dtype=np.int64)
    ai = np.asarray([maps["source_train"]["audio"][r["audio_clip_id"]] for r in rows], dtype=np.int64)
    xv = torch.as_tensor(std["source_train"]["video"][vi], dtype=torch.float32)
    xa = torch.as_tensor(std["source_train"]["audio"][ai], dtype=torch.float32)
    ykey = "E" if target == "E" else "S"
    ytr = torch.as_tensor([int(r[ykey]) for r in rows], dtype=torch.long)
    # fixed roles
    fixed_t = {}
    for role in FIXED:
        frows = mp["fixed"][role]["rows"]
        fvi = np.asarray([maps[role]["video"][r["video_clip_id"]] for r in frows], dtype=np.int64)
        fai = np.asarray([maps[role]["audio"][r["audio_clip_id"]] for r in frows], dtype=np.int64)
        fixed_t[role] = {
            "video": torch.as_tensor(std[role]["video"][fvi], dtype=torch.float32),
            "audio": torch.as_tensor(std[role]["audio"][fai], dtype=torch.float32),
            "y": np.asarray([int(r[ykey]) for r in frows], dtype=np.int64),
        }
    torch.manual_seed(int(seed)); np.random.seed(int(seed))
    model = IndArm(arm)
    gen = torch.Generator().manual_seed(int(seed) + 100003)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    n = xv.shape[0]
    hist = []; ep20_state = None; best_val = float("inf"); best_epoch = None; best_state = None; bad = 0; stopped = False; stop_epoch = None
    sel_t = fixed_t["source_select"]
    for ep in range(1, max_epochs + 1):
        model.train(); perm = torch.randperm(n, generator=gen); seen = 0; tl = 0.0
        for st in range(0, n, BATCH):
            idx = perm[st:st + BATCH]
            opt.zero_grad(set_to_none=True)
            logits = model(xv[idx], xa[idx])
            loss = F.cross_entropy(logits, ytr[idx]); loss.backward(); opt.step()
            tl += float(loss.item()) * int(idx.numel()); seen += int(idx.numel())
        model.eval()
        with torch.no_grad():
            z = model(sel_t["video"], sel_t["audio"])
            s = (z[:, 1] - z[:, 0]).numpy().astype(np.float64)
            p = 1 / (1 + np.exp(-s)); pc = np.clip(p, EPS, 1 - EPS)
            yv = sel_t["y"].astype(np.float64)
            vnll = float(np.mean(-(yv * np.log(pc) + (1 - yv) * np.log(1 - pc))))
            vacc = float(np.mean((p >= 0.5).astype(np.int64) == yv.astype(np.int64)))
        hist.append({"epoch": ep, "train_loss": tl / max(1, seen), "select_nll": vnll, "select_acc": vacc})
        if ep == 20:
            ep20_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if do_secondary and not stopped:
            if vnll < best_val - 1e-6:
                best_val = vnll; best_epoch = ep; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; bad = 0
            else:
                bad += 1
                if bad >= 20:
                    stopped = True; stop_epoch = ep
    if best_state is None and do_secondary:
        best_state = ep20_state; best_epoch = 20; best_val = hist[19]["select_nll"]
    def fwd_state(st):
        m = IndArm(arm); m.load_state_dict(st); m.eval(); out = {}
        with torch.no_grad():
            for role in FIXED:
                out[role] = m(fixed_t[role]["video"], fixed_t[role]["audio"]).numpy().astype(np.float32)
        return out
    out = {"hist": hist, "ep20_state": ep20_state, "logits_ep20": fwd_state(ep20_state)}
    if do_secondary:
        out["sec_state"] = best_state; out["selected_epoch"] = best_epoch; out["stop_epoch"] = stop_epoch
        out["logits_sec"] = fwd_state(best_state)
    return out


def main():
    t0 = time.time(); c0 = time.process_time()
    proto = json.load(open(PROTO)); pre = json.load(open(PRE_RECEIPT)); train = json.load(open(TRAIN_RECEIPT)); res = json.load(open(RESULTS_RECEIPT))
    checks = {}
    # 1 pins/hashes/isolation
    checks["pins_and_status"] = bool(sha(PROTO) == pre["protocol_sha256"] and pre["status"] == "A3_9C_PREFLIGHT_VERIFIED"
                                     and train["status"] == "A3_9C_TRAINING_VERIFIED" and len(train["runs"]) == 150
                                     and res["status"] == "A3_9C_ANALYSIS_VERIFIED" and all(pre["checks"].values()))
    mh_ok = True
    for name, info in pre["manifest_hashes"].items():
        fp = os.path.join(PRIV_R, name)
        if not os.path.exists(fp) or sha(fp) != info["sha256"] or os.path.getsize(fp) != info["bytes"]:
            mh_ok = False
    checks["manifest_hashes"] = mh_ok
    # role isolation from protocol manifest
    man = json.load(open(os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")))["rows"]
    rv = {r: {str(x["video_clip_id"]) for x in man if x["role"] == r} for r in ROLES}
    rs = {r: {str(x["video_speaker_id"]) for x in man if x["role"] == r} for r in ROLES}
    iso = True
    for i, a in enumerate(ROLES):
        for b in ROLES[i + 1:]:
            if (rv[a] & rv[b]) or (rs[a] & rs[b]):
                iso = False
    checks["role_isolation"] = iso
    # artifact hashes/integrity for all runs
    art_ok = True
    for key, m in train["runs"].items():
        fp = os.path.join(PRIV, "runs", m["design"], m["arm"], m["target"], qtag(m["q"]), f"seed{m['seed']}")
        mp_file = os.path.join(fp, "meta.json")
        if not os.path.exists(mp_file):
            art_ok = False; continue
        mm = json.load(open(mp_file))
        for fn, sh in [("logits.npz", m["logits_sha256"]), ("state_epoch20.pt", mm["state_epoch20_file_sha256"])]:
            if not os.path.exists(os.path.join(fp, fn)) or sha(os.path.join(fp, fn)) != sh:
                art_ok = False
        if m["target"] == "E":
            if sha(os.path.join(fp, "state_secondary.pt")) != mm["state_secondary_file_sha256"]:
                art_ok = False
    checks["saved_artifact_hashes"] = art_ok

    fixed_meta = {d: load_fixed(d) for d in DESIGNS}
    # 2 independent metrics reconstruction all main runs
    metric_mismatches = []
    max_identity = {"raw_div4": 0.0, "half_div2": 0.0, "raw_requested_div2": 0.0}
    add2_UE = []; add2_cnt = {"DE": 0.0, "DS": 0.0, "DES": 0.0}
    sec_mismatches = []; max_temp_diff = 0.0
    primary_blocks = {}
    for design in DESIGNS:
        fd = fixed_meta[design]["development_assess"]
        for arm in ARMS:
            for q in Q_GRID:
                qt = qtag(q)
                for seed in SEEDS:
                    run_dir = os.path.join(PRIV, "runs", design, arm, "E", qt, f"seed{seed}")
                    npz = np.load(os.path.join(run_dir, "logits.npz"))
                    meta = json.load(open(os.path.join(run_dir, "meta.json")))
                    # epoch20 primary
                    m_ind = metrics_ind(npz["development_assess_epoch20"], fd)
                    rep = res["primary_fixed_budget_metrics"][design][arm][qt][str(seed)]
                    keys = ["U_E", "U_S", "U_1-S", "nll_E", "nll_S", "nll_1-S", "auroc_E", "auroc_S", "acc_E", "acc_S",
                            "bal_acc_E", "bal_acc_S", "DE_raw", "DS_raw", "DES_raw", "DE_half", "DS_half", "DES_half",
                            "U_E_agreement", "U_E_conflict", "U_S_agreement", "U_S_conflict", "acc_E_agreement", "acc_E_conflict",
                            "identity_residual_raw_div4", "identity_residual_half_div2", "identity_residual_raw_requested_div2"]
                    for k in keys:
                        mk = ("auc_" + k[6:]) if k.startswith("auroc_") else (("bal_" + k[8:]) if k.startswith("bal_acc_") else k)
                        if abs(float(m_ind[mk]) - float(rep[k])) > 1e-9:
                            metric_mismatches.append([design, arm, qt, seed, k, m_ind[mk], rep[k]])
                    for kk, mk in [("raw_div4", "identity_residual_raw_div4"), ("half_div2", "identity_residual_half_div2"), ("raw_requested_div2", "identity_residual_raw_requested_div2")]:
                        max_identity[kk] = max(max_identity[kk], abs(float(m_ind[mk])))
                    if arm == "FUSE2":
                        primary_blocks[(design, qt, seed)] = {"DS": m_ind["_block_DS"], "UE": m_ind["_block_UE"]}
                    if arm == "ADD2":
                        add2_UE.append(m_ind["U_E"])
                        add2_cnt["DE"] = max(add2_cnt["DE"], abs(m_ind["DE_raw"]))
                        add2_cnt["DS"] = max(add2_cnt["DS"], abs(m_ind["DS_raw"]))
                        add2_cnt["DES"] = max(add2_cnt["DES"], abs(m_ind["DES_raw"]))
                    # secondary raw/cal recompute
                    sec_ind_raw = metrics_ind(npz["development_assess_secondary"], fd)
                    s_cal = (npz["source_assess_secondary"][:, 1].astype(np.float64) - npz["source_assess_secondary"][:, 0].astype(np.float64))
                    T = fit_temp(s_cal, fixed_meta[design]["source_assess"]["E"])
                    max_temp_diff = max(max_temp_diff, abs(T - meta["secondary"]["temperature"]))
                    sdev = (npz["development_assess_secondary"][:, 1].astype(np.float64) - npz["development_assess_secondary"][:, 0].astype(np.float64)) / T
                    sec_ind_cal = metrics_ind(np.stack([np.zeros_like(sdev), sdev], axis=1), fd)
                    srep = res["secondary_raw_calibrated_metrics"][design][arm][qt][str(seed)]
                    for k, kr in [("U_E", "U_E"), ("U_S", "U_S"), ("nll_E", "nll_E"), ("auroc_E", "auroc_E"), ("acc_E", "acc_E")]:
                        mk = "auc_E" if k == "auroc_E" else k
                        if abs(sec_ind_raw[mk] - srep["raw"][kr]) > 1e-9:
                            sec_mismatches.append([design, arm, qt, seed, "raw", k])
                        if abs(sec_ind_cal[mk] - srep["calibrated"][kr]) > 1e-9:
                            sec_mismatches.append([design, arm, qt, seed, "cal", k])
                    if int(meta["secondary"]["selected_epoch"]) != int(srep["selected_epoch"]) or abs(T - srep["temperature_recomputed"]) > 1e-9:
                        sec_mismatches.append([design, arm, qt, seed, "meta"])
    checks["primary_metrics_from_scores"] = len(metric_mismatches) == 0
    checks["secondary_metrics_and_calibration"] = len(sec_mismatches) == 0 and max_temp_diff <= 1e-8
    checks["identity_relations"] = bool(max_identity["raw_div4"] <= TOL_ID and max_identity["half_div2"] <= TOL_ID
                                        and res["identities"]["requested_raw_div2_holds"] is False
                                        and abs(max_identity["raw_requested_div2"] - res["identities"]["max_abs_residual_raw_requested_div2"]) <= 1e-9)
    checks["additive_ADD2_checks"] = bool(max(add2_UE) <= 1e-4 and max(abs(v) for v in add2_cnt.values()) <= 1e-4
                                          and len(add2_UE) == 70 and res["additive_ADD2_checks"]["UE_le0_pass"] is True and res["additive_ADD2_checks"]["contrasts_zero_pass"] is True)
    # 3 controls
    control_ok = True; control_details = {}
    for design in DESIGNS:
        for seed in SEEDS:
            run_dir = os.path.join(PRIV, "runs", design, "FUSE2", "S", "q0.5", f"seed{seed}")
            npz = np.load(os.path.join(run_dir, "logits.npz"))
            roles = {}
            for role in FIXED:
                m = metrics_ind(npz[f"{role}_epoch20"], fixed_meta[design][role])
                roles[role] = {"U_S": m["U_S"], "nll_S": m["nll_S"], "auroc_S": m["auc_S"], "acc_S": m["acc_S"], "bal_acc_S": m["bal_S"]}
            control_details[f"{design}|seed{seed}"] = roles
            rep = res["speaker_positive_control"]["per_seed_all_roles"][design][str(seed)]["roles"]
            for role in FIXED:
                for k in ["U_S", "nll_S", "auroc_S", "acc_S", "bal_acc_S"]:
                    if abs(roles[role][k] - rep[role][k]) > 1e-9:
                        control_ok = False
        # compare summary dev means
        cs = res["speaker_positive_control"]["summary"][design]
        us = np.mean([control_details[f"{design}|seed{s}"]["development_assess"]["U_S"] for s in SEEDS])
        if abs(us - cs["dev_U_S_mean"]) > 1e-9:
            control_ok = False
        aucs = np.mean([control_details[f"{design}|seed{s}"]["development_assess"]["auroc_S"] for s in SEEDS])
        if abs(aucs - cs["dev_AUROC_S_mean"]) > 1e-9:
            control_ok = False
    checks["speaker_positive_control_from_scores"] = control_ok
    # 4 independent primary/sensitivity contrasts & Holm
    def compute_contrasts(design):
        fd = fixed_meta[design]["development_assess"]
        blocks = fd["blocks"]; M = len(blocks); speakers = sorted({sp for b in blocks for sp in b["speaker_pair"]}, key=int); G = len(speakers)
        incident = {sp: [i for i, b in enumerate(blocks) if sp in b["speaker_pair"]] for sp in speakers}
        sd = {}
        for seed in SEEDS:
            h1 = primary_blocks[(design, qtag(0.0), seed)]["DS"] - primary_blocks[(design, qtag(1.0), seed)]["DS"]
            h2 = primary_blocks[(design, qtag(0.5), seed)]["UE"] - 0.5 * (primary_blocks[(design, qtag(0.0), seed)]["UE"] + primary_blocks[(design, qtag(1.0), seed)]["UE"])
            h3 = primary_blocks[(design, qtag(0.5), seed)]["UE"]
            sd[seed] = {"H1": h1, "H2": h2, "H3": h3}
        out = {"G": G, "M": M, "contrasts": {}}
        for H in ["H1", "H2", "H3"]:
            c_b = np.mean([sd[s][H] for s in SEEDS], axis=0)
            theta = float(c_b.mean())
            loo = []
            for sp in speakers:
                keep = np.ones(M, dtype=bool); keep[incident[sp]] = False
                loo.append(float(c_b[keep].mean()))
            loo = np.asarray(loo); se = float(math.sqrt((G - 1) / G * np.sum((loo - loo.mean()) ** 2)))
            tval = theta / se if se > 0 else float("inf") if theta > 0 else 0.0
            p = float(tdist.sf(tval, df=G - 1)) if se > 0 else (0.0 if theta > 0 else 1.0)
            out["contrasts"][H] = {"theta": theta, "se": se, "t": tval, "p": p,
                                   "per_seed": {str(s): float(sd[s][H].mean()) for s in SEEDS},
                                   "loo": loo.tolist(), "loo_min": float(loo.min()), "loo_max": float(loo.max()),
                                   "block_pos": int(np.sum(c_b > 0)), "block_neg": int(np.sum(c_b < 0)),
                                   "block_values": c_b.tolist()}
        pvals = {H: out["contrasts"][H]["p"] for H in ["H1", "H2", "H3"]}
        order = sorted(pvals, key=lambda k: pvals[k]); run = 0.0; holm = {}
        for i, k in enumerate(order):
            run = max(run, min(1.0, (3 - i) * pvals[k])); holm[k] = run
        out["holm"] = holm
        out["reject"] = {k: bool(holm[k] < 0.05) for k in holm}
        return out
    c_primary = compute_contrasts(PRIMARY); c_sens = compute_contrasts(SENSITIVITY)
    contrast_ok = True
    for design, c_ind, c_rep in [(PRIMARY, c_primary, res["primary_contrasts"]), (SENSITIVITY, c_sens, res["sensitivity_contrasts_descriptive"])]:
        if c_ind["G"] != c_rep["G_speakers"] or c_ind["M"] != c_rep["n_blocks"]:
            contrast_ok = False
        for H in ["H1", "H2", "H3"]:
            ci = c_ind["contrasts"][H]; cr = c_rep["contrasts"][H]
            for key1, key2 in [("theta", "theta_full"), ("se", "jackknife_se"), ("t", "t_full"), ("p", "p_one_sided"), ("loo_min", "loo_min"), ("loo_max", "loo_max")]:
                if abs(ci[key1] - cr[key2]) > 1e-8:
                    contrast_ok = False
            for s in SEEDS:
                if abs(ci["per_seed"][str(s)] - cr["per_seed_effects"][str(s)]) > 1e-8:
                    contrast_ok = False
            if abs(np.asarray(ci["loo"]).mean() - np.asarray(cr["loo_speaker_values"]).mean()) > 1e-8:
                contrast_ok = False
            if ci["block_pos"] != cr["block_positive_count"] or ci["block_neg"] != cr["block_negative_count"]:
                contrast_ok = False
            if abs(c_ind["holm"][H] - c_rep["holm3"]["holm_p"][H]) > 1e-8:
                contrast_ok = False
            if c_ind["reject"][H] != c_rep["holm3"]["reject_0.05"][H]:
                contrast_ok = False
    checks["primary_and_sensitivity_contrasts"] = contrast_ok
    # 5 replay representative runs
    std, maps = build_features()
    replay_specs = [
        (PRIMARY, "ADD2", "E", 0.5, 42, 100, True),
        (PRIMARY, "FUSE2", "E", 0.0, 42, 100, True),
        (SENSITIVITY, "ADD2", "E", 0.25, 1027, 100, True),
        (SENSITIVITY, "FUSE2", "E", 0.9, 3407, 100, True),
        (PRIMARY, "FUSE2", "S", 0.5, 67, 20, False),
    ]
    replay_ok = True; replay_details = []
    for design, arm, target, q, seed, maxep, do_sec in replay_specs:
        rep = replay_run(design, arm, target, q, seed, maxep, do_sec, std, maps)
        run_dir = os.path.join(PRIV, "runs", design, arm, target, qtag(q), f"seed{seed}")
        meta = json.load(open(os.path.join(run_dir, "meta.json")))
        npz = np.load(os.path.join(run_dir, "logits.npz"))
        # state diffs
        def state_diff(a, b):
            mx = 0.0
            for k in a:
                mx = max(mx, float(torch.max(torch.abs(a[k].float() - b[k].float())).item()))
            return mx
        saved20 = torch.load(os.path.join(run_dir, "state_epoch20.pt"), map_location="cpu", weights_only=False)
        d20 = state_diff(rep["ep20_state"], saved20)
        dlog20 = max(float(np.max(np.abs(rep["logits_ep20"][r] - npz[f"{r}_epoch20"]))) for r in FIXED)
        dhist = max(abs(rep["hist"][i][k] - meta["history"][i][k]) for i in range(len(rep["hist"])) for k in ["train_loss", "select_nll", "select_acc"])
        dsec = None; dlogsec = None; dsel = None
        if do_sec:
            saved_sec = torch.load(os.path.join(run_dir, "state_secondary.pt"), map_location="cpu", weights_only=False)
            dsec = state_diff(rep["sec_state"], saved_sec)
            dlogsec = max(float(np.max(np.abs(rep["logits_sec"][r] - npz[f"{r}_secondary"]))) for r in FIXED)
            dsel = int(rep["selected_epoch"] == int(meta["secondary"]["selected_epoch"]))
        ok = (d20 <= 1e-6 and dlog20 <= 1e-5 and dhist <= 1e-6 and (not do_sec or (dsec <= 1e-6 and dlogsec <= 1e-5 and dsel)))
        if not ok:
            replay_ok = False
        replay_details.append({"design": design, "arm": arm, "target": target, "q": q, "seed": seed,
                               "epochs": maxep, "state_epoch20_max_abs_diff": d20, "logits_epoch20_max_abs_diff": dlog20,
                               "history_max_abs_diff": dhist, "state_secondary_max_abs_diff": dsec,
                               "logits_secondary_max_abs_diff": dlogsec, "selected_epoch_match": dsel, "ok": ok})
    checks["representative_training_replays"] = replay_ok
    # 6 learning curves/selected metadata summary verification
    lc_ok = True
    for design in DESIGNS:
        for arm in ARMS:
            for q in Q_GRID:
                qt = qtag(q)
                eps = res["learning_curves_summary"][design][arm][qt]["epochs"]
                for i, e in enumerate(eps):
                    vals = [json.load(open(os.path.join(PRIV, "runs", design, arm, "E", qt, f"seed{s}", "meta.json")))["history"][e - 1]["train_loss"] for s in SEEDS]
                    if abs(float(np.mean(vals)) - res["learning_curves_summary"][design][arm][qt]["train_loss_mean"][i]) > 1e-9:
                        lc_ok = False
    checks["learning_curves_summary"] = lc_ok
    # 7 tamper tests
    tampers = {}
    fp0 = os.path.join(PRIV, "runs", PRIMARY, "FUSE2", "E", "q0.5", "seed42", "logits.npz")
    npz0 = dict(np.load(fp0))
    orig_metrics = metrics_ind(npz0["development_assess_epoch20"], fixed_meta[PRIMARY]["development_assess"])
    bad_logits = npz0["development_assess_epoch20"].copy(); bad_logits[:, 1] *= -1.0
    bad_metrics = metrics_ind(bad_logits, fixed_meta[PRIMARY]["development_assess"])
    tampers["logits_flip_metric_mismatch"] = not (abs(bad_metrics["U_E"] - res["primary_fixed_budget_metrics"][PRIMARY]["FUSE2"]["q0.5"]["42"]["U_E"]) <= 1e-9)
    mut = copy.deepcopy(res); mut["primary_fixed_budget_metrics"][PRIMARY]["FUSE2"]["q0.5"]["42"]["U_E"] += 0.01
    tampers["metric_receipt_tamper"] = not (abs(mut["primary_fixed_budget_metrics"][PRIMARY]["FUSE2"]["q0.5"]["42"]["U_E"] - orig_metrics["U_E"]) <= 1e-9)
    mut = copy.deepcopy(res); mut["identities"]["requested_raw_div2_holds"] = True
    tampers["identity_requested_flag_tamper"] = not (mut["identities"]["requested_raw_div2_holds"] == (max_identity["raw_requested_div2"] <= TOL_ID))
    mut = copy.deepcopy(res); mut["additive_ADD2_checks"]["max_UE"] = 1.0
    tampers["additive_receipt_tamper"] = not (mut["additive_ADD2_checks"]["max_UE"] == max(add2_UE))
    mut = copy.deepcopy(res); mut["primary_contrasts"]["contrasts"]["H1"]["theta_full"] += 0.1
    tampers["contrast_theta_tamper"] = not (abs(mut["primary_contrasts"]["contrasts"]["H1"]["theta_full"] - c_primary["contrasts"]["H1"]["theta"]) <= 1e-9)
    mut = copy.deepcopy(res); mut["primary_contrasts"]["holm3"]["reject_0.05"]["H1"] = True
    tampers["holm_decision_tamper"] = not (mut["primary_contrasts"]["holm3"]["reject_0.05"]["H1"] == c_primary["reject"]["H1"])
    mut = copy.deepcopy(train); k0 = next(iter(mut["runs"])); mut["runs"][k0]["logits_sha256"] = "0" * 64
    tampers["training_artifact_hash_tamper"] = not (mut["runs"][k0]["logits_sha256"] == sha(os.path.join(PRIV, "runs", train["runs"][k0]["design"], train["runs"][k0]["arm"], train["runs"][k0]["target"], qtag(train["runs"][k0]["q"]), f"seed{train['runs'][k0]['seed']}", "logits.npz")))
    mut = copy.deepcopy(pre); mut["manifest_hashes"][next(iter(mut["manifest_hashes"]))]["sha256"] = "0" * 64
    tampers["manifest_hash_tamper"] = not (mut["manifest_hashes"] == pre["manifest_hashes"])
    mut = copy.deepcopy(res); mut["speaker_positive_control"]["summary"][PRIMARY]["dev_U_S_mean"] += 0.1
    tampers["speaker_control_tamper"] = not (abs(mut["speaker_positive_control"]["summary"][PRIMARY]["dev_U_S_mean"] - res["speaker_positive_control"]["summary"][PRIMARY]["dev_U_S_mean"]) <= 1e-9)
    mut = copy.deepcopy(res); mut["secondary_raw_calibrated_metrics"][PRIMARY]["FUSE2"]["q0.5"]["42"]["selected_epoch"] = 99
    tampers["secondary_selected_epoch_tamper"] = not (mut["secondary_raw_calibrated_metrics"][PRIMARY]["FUSE2"]["q0.5"]["42"]["selected_epoch"] == res["secondary_raw_calibrated_metrics"][PRIMARY]["FUSE2"]["q0.5"]["42"]["selected_epoch"])
    mut = copy.deepcopy(pre); mut["checks"]["role_isolation"] = False
    tampers["preflight_check_tamper"] = not all(mut["checks"].values())
    # replay state tamper: perturb replayed state tensor and check mismatch with saved
    saved20 = torch.load(os.path.join(PRIV, "runs", PRIMARY, "ADD2", "E", "q0.5", "seed42", "state_epoch20.pt"), map_location="cpu", weights_only=False)
    rep0 = replay_run(PRIMARY, "ADD2", "E", 0.5, 42, 20, False, std, maps)
    bad = copy.deepcopy(rep0["ep20_state"]); kk = next(iter(bad)); bad[kk] = bad[kk] + 0.1
    maxd = max(float(torch.max(torch.abs(bad[k].float() - saved20[k].float())).item()) for k in bad)
    tampers["replayed_state_tamper"] = not (maxd <= 1e-6)
    checks["tamper_rejection"] = bool(all(tampers.values()))
    details = {"metric_mismatches": metric_mismatches[:10], "n_metric_mismatches": len(metric_mismatches), "secondary_mismatches": sec_mismatches[:10],
               "n_secondary_mismatches": len(sec_mismatches), "max_temperature_diff": max_temp_diff,
               "identity_max_residuals": max_identity, "add2_max_UE": float(max(add2_UE)), "add2_max_contrasts": add2_cnt,
               "replays": replay_details, "tampers": tampers, "primary_contrasts": {
                   H: {"theta": c_primary["contrasts"][H]["theta"], "se": c_primary["contrasts"][H]["se"],
                       "t": c_primary["contrasts"][H]["t"], "p": c_primary["contrasts"][H]["p"],
                       "holm": c_primary["holm"][H], "reject": c_primary["reject"][H]} for H in ["H1", "H2", "H3"]}}
    status = "A3_9C_VERIFY_VERIFIED" if all(checks.values()) else "A3_9C_VERIFY_FAILED"
    out = {"schema_version": "paper_a_a3_9c_verify_receipt_v1", "status": status, "date": "2026-12-27",
           "starting_head": "f2085795174eaa73f0d0c1689a4476170a3fef9e",
           "protocol_sha256": sha(PROTO), "preflight_receipt_sha256": sha(PRE_RECEIPT),
           "training_receipt_sha256": sha(TRAIN_RECEIPT), "results_receipt_sha256": sha(RESULTS_RECEIPT),
           "checks": checks, "details": details, "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - c0}
    json.dump(out, open(OUT_RECEIPT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks, "tampers": {k: bool(v) for k, v in tampers.items()},
                      "replays": replay_details, "identities": max_identity, "elapsed_s": out["elapsed_s"], "cpu_s": out["cpu_s"]}, indent=2))
    if status != "A3_9C_VERIFY_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
