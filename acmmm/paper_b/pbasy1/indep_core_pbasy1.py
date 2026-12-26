#!/usr/bin/env python3
"""Independent PB-ASY1 verification core (no production recurrence/model/metric imports)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion"
PUBLIC = os.path.join(REPO_ROOT, "acmmm", "paper_b")
PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbasy"
PBN3C_STD = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3c/standardized"
PBN3A_ANN = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3a/annotations/60fps/wear_split_1.json"
PROTOCOL_PATH = os.path.join(PUBLIC, "pbasy", "CMJ_PBASY_PROTOCOL_FROZEN.json")
PROTOCOL_SHA = "8260604a1549ca76a9104708468df55e5c46cfcebe11fc61dd51ce3b01f223a5"
SEEDS = [42, 1027, 3407, 67, 666]
GROUPS = {"G0": ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"],
          "G1": ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
          "G2": ["sbj_3", "sbj_7", "sbj_11", "sbj_15"],
          "G3": ["sbj_4", "sbj_8", "sbj_12", "sbj_16"]}
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
EXPECTED_T = {1: 5554, 2: 7126, 3: 8340, 4: 6381, 5: 4299, 6: 5005, 7: 5704, 8: 4988, 9: 4330,
              10: 7968, 11: 4442, 12: 6538, 13: 7954, 14: 6400, 15: 5204, 16: 7018, 17: 6180}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def pnum(p):
    return int(p.split("_")[1])


class OwnProj(nn.Sequential):
    def __init__(self, din, dout=128):
        super().__init__(nn.Linear(din, dout, bias=True), nn.ReLU(),
                         nn.LayerNorm(dout, eps=1e-5, elementwise_affine=True))


class OwnCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(128, 128, num_layers=1, bias=True, batch_first=False)
        self.wa = nn.Linear(128, 1, bias=True)
        self.wb = nn.Linear(256, 128, bias=True)
        self.wo = nn.Linear(256, 19, bias=True)


class OwnM1(nn.Module):
    def __init__(self):
        super().__init__(); self.inertial_proj = OwnProj(600)
        self.gru = nn.GRU(128, 128, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(128, 19, bias=True)


class OwnM2(nn.Module):
    def __init__(self):
        super().__init__(); self.inertial_proj = OwnProj(600); self.visual_proj = OwnProj(2048)
        self.gru = nn.GRU(256, 128, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(128, 19, bias=True)


class OwnM34(nn.Module):
    def __init__(self, delay_conditioned):
        super().__init__(); self.delay_conditioned = bool(delay_conditioned)
        self.inertial_proj = OwnProj(600); self.visual_proj = OwnProj(2048)
        inp = 257 + (1 if self.delay_conditioned else 0)
        self.gru = nn.GRU(inp, 128, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(128, 19, bias=True)


class OwnM5(nn.Module):
    def __init__(self):
        super().__init__(); self.inertial_proj = OwnProj(600); self.visual_proj = OwnProj(2048)
        self.core = OwnCore()


def own_build_load(method, rotation, seed, device):
    path = os.path.join(PRIVATE, "checkpoints", f"method{int(method)}_rotation{int(rotation)}_seed{int(seed)}.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if method == 1:
        m = OwnM1()
    elif method == 2:
        m = OwnM2()
    elif method == 3:
        m = OwnM34(False)
    elif method == 4:
        m = OwnM34(True)
    elif method == 5:
        m = OwnM5()
    else:
        raise ValueError(method)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m.to(device), ck


def own_model_param_count(method):
    torch.manual_seed(0)
    m = [None, OwnM1, OwnM2, lambda: OwnM34(False), lambda: OwnM34(True), OwnM5][method]()
    return int(sum(p.numel() for p in m.parameters()))


_ANN = None
_STD_CACHE = {}


def own_labels(participant, T):
    global _ANN
    if _ANN is None:
        raw = json.load(open(PBN3A_ANN, "r", encoding="utf-8"))
        _ANN = raw
    raw = _ANN
    dict_lbl = {str(k): int(v) for k, v in raw["label_dict"].items()}
    ints = []
    for ann in raw["database"][participant]["annotations"]:
        s, e = float(ann["segment"][0]), float(ann["segment"][1])
        cid = int(dict_lbl[str(ann["label"])]) + 1
        ints.append((s, e, cid))
    mid = 0.5 * np.arange(int(T), dtype=np.float64) + 0.5
    out = np.zeros(int(T), dtype=np.int64)
    for s, e, cid in ints:
        m = (mid >= s) & (mid < e)
        out[m] = cid
    return out


def own_load_features(rotation, participant):
    key = (int(rotation), participant)
    if key not in _STD_CACHE:
        inert = np.load(os.path.join(PBN3C_STD, f"rotation{int(rotation)}", f"{participant}_inertial.npy"), allow_pickle=False)
        vis = np.load(os.path.join(PBN3C_STD, f"rotation{int(rotation)}", f"{participant}_visual.npy"), allow_pickle=False)
        _STD_CACHE[key] = (inert, vis)
    inert, vis = _STD_CACHE[key]
    T = int(inert.shape[0])
    return (torch.as_tensor(np.asarray(inert, dtype=np.float32)),
            torch.as_tensor(np.asarray(vis, dtype=np.float32)),
            own_labels(participant, T), T)


def own_trace(regime, rotation, participant, T):
    T = int(T)
    if regime.startswith("fixed"):
        d = int(regime[5:])
        return np.full(T, d, dtype=np.int64)
    if regime == "iid_uniform_0_8":
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([9200, int(rotation), pnum(participant), 5])))
        return rng.integers(0, 9, size=T).astype(np.int64)
    if regime == "correlated_0_8":
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([9200, int(rotation), pnum(participant), 6])))
        out = np.empty(T, dtype=np.int64)
        cur = int(rng.integers(0, 9)); out[0] = cur
        for t in range(1, T):
            if float(rng.random()) >= 0.8:
                cur = int(rng.integers(0, 9))
            out[t] = cur
        return out
    raise ValueError(regime)


def own_schedule(delays):
    d = np.asarray(delays, dtype=np.int64); T = int(d.shape[0])
    origins = []; arrivals = []
    for s in range(T):
        ds = int(d[s])
        if ds >= 0 and s + ds < T:
            origins.append(s); arrivals.append(s + ds)
    origins = np.asarray(origins, dtype=np.int64); arrivals = np.asarray(arrivals, dtype=np.int64)
    if origins.size:
        order = np.lexsort((origins, arrivals)); origins = origins[order]; arrivals = arrivals[order]
    return {"origins": origins, "arrivals": arrivals, "T": T, "n_arrivals": int(origins.size)}


def own_scan(a, c, mprev):
    A = a.reshape(-1).clone(); B = c.clone(); L = int(A.shape[0]); step = 1
    while step < L:
        nA = torch.cat([A[:step], A[step:] * A[:-step]], 0)
        nB = torch.cat([B[:step], A[step:].unsqueeze(-1) * B[:-step] + B[step:]], 0)
        A, B = nA, nB; step *= 2
    return A.unsqueeze(-1) * mprev.unsqueeze(0) + B


def own_correctable_chunk(core, x_emb, vis_get, arr_o, arr_t, state, transport):
    L = int(x_emb.shape[0]); H = 128; dev = x_emb.device
    c_out, hnew = core.gru(x_emb.unsqueeze(1), state["h"])
    cseq = c_out.squeeze(1)
    aseq = 0.01 + 0.98 * torch.sigmoid(core.wa(cseq)).squeeze(-1)
    P_PREV = state["P_prev"]
    Pseq = P_PREV + torch.cumsum(torch.log(aseq).to(torch.float64), 0)
    N = len(arr_o)
    cinj = torch.zeros((L, H), dtype=x_emb.dtype, device=dev)
    consumed = set()
    if N:
        arr_o = np.asarray(arr_o, dtype=np.int64); arr_t = np.asarray(arr_t, dtype=np.int64)
        cs_list = []; Ps_list = []
        for s in arr_o.tolist():
            if state["start"] <= s < state["start"] + L:
                cs_list.append(cseq[s - state["start"]]); Ps_list.append(Pseq[s - state["start"]])
            else:
                if s not in state["pending"]:
                    raise RuntimeError("pending missing")
                cs_list.append(state["pending"][s][0].to(dev, dtype=x_emb.dtype))
                Ps_list.append(state["pending"][s][1].to(dev, dtype=torch.float64))
                consumed.add(s)
        c_arr = torch.stack(cs_list, 0); P_arr = torch.stack(Ps_list, 0)
        vemb = vis_get(arr_o)
        b = torch.tanh(core.wb(torch.cat([c_arr, vemb], dim=-1)))
        tidx = torch.as_tensor(arr_t, dtype=torch.long, device=dev)
        if transport:
            fac = torch.exp(Pseq.index_select(0, tidx) - P_arr).to(x_emb.dtype)
            contrib = b * fac.unsqueeze(-1)
        else:
            contrib = b
        cinj = cinj.index_add(0, tidx, contrib)
    mseq = own_scan(aseq, cinj, state["m"])
    logits = core.wo(torch.cat([cseq, mseq], dim=-1))
    new_state = {"h": hnew, "m": mseq[-1], "P_prev": Pseq[-1], "pending": {}, "start": state["start"] + L}
    # retain old pending not consumed whose arrival >= new start
    pa = state["pending_arrival"]
    for s, ent in state["pending"].items():
        if s in consumed:
            continue
        if pa.get(s, 10**18) >= new_state["start"]:
            new_state["pending"][s] = ent
    return logits, new_state, {"cseq": cseq, "Pseq": Pseq, "aseq": aseq, "mseq": mseq}


def own_infer(method, models, inertial, visual, delays, device, chunk=128):
    """Independent inference for method 1..7; models dict has 1..5."""
    T = int(inertial.shape[0])
    with torch.no_grad():
        if method == 1:
            m = models[1]
            outs = []; h = torch.zeros((1, 1, 128), dtype=torch.float32, device=device)
            for a in range(0, T, chunk):
                b = min(T, a + chunk)
                x = m.inertial_proj(inertial[a:b].to(device))
                o, h = m.gru(x.unsqueeze(1), h)
                outs.append(m.classifier(o.squeeze(1)))
                h = h.detach()
            return torch.cat(outs, 0), {"n_arrivals": 0, "visual_rows_read": 0}
        if method == 2:
            m = models[2]
            outs = []; h = torch.zeros((1, 1, 128), dtype=torch.float32, device=device)
            for a in range(0, T, chunk):
                b = min(T, a + chunk)
                x = torch.cat([m.inertial_proj(inertial[a:b].to(device)),
                               m.visual_proj(visual[a:b].to(device))], dim=-1)
                o, h = m.gru(x.unsqueeze(1), h)
                outs.append(m.classifier(o.squeeze(1)))
                h = h.detach()
            return torch.cat(outs, 0), {"n_arrivals": T, "visual_rows_read": T}
        if method in (3, 4):
            m = models[method]
            sched = own_schedule(delays)
            oo = sched["origins"]; aa = sched["arrivals"]
            outs = []; h = torch.zeros((1, 1, 128), dtype=torch.float32, device=device)
            for a in range(0, T, chunk):
                b = min(T, a + chunk); L = b - a
                lo = int(np.searchsorted(aa, a, side="left")); hi = int(np.searchsorted(aa, b, side="left"))
                o_arr = oo[lo:hi]; t_loc = aa[lo:hi] - a; d_arr = aa[lo:hi] - oo[lo:hi]
                xemb = m.inertial_proj(inertial[a:b].to(device))
                vsum = torch.zeros((L, 128), dtype=torch.float32, device=device)
                cnt = torch.zeros((L,), dtype=torch.float32, device=device)
                dsum = torch.zeros((L,), dtype=torch.float32, device=device)
                if len(o_arr):
                    vraw = visual[torch.as_tensor(o_arr, dtype=torch.long)].to(device)
                    vemb = m.visual_proj(vraw)
                    ti = torch.as_tensor(t_loc, dtype=torch.long, device=device)
                    vsum = vsum.index_add(0, ti, vemb)
                    cnt = cnt.index_add(0, ti, torch.ones((len(o_arr),), dtype=torch.float32, device=device))
                    dsum = dsum.index_add(0, ti, torch.as_tensor(d_arr, dtype=torch.float32, device=device))
                if m.delay_conditioned:
                    md = torch.where(cnt > 0, dsum / torch.clamp(cnt, min=1.0), torch.zeros_like(cnt)) / 8.0
                    x = torch.cat([xemb, vsum, cnt.unsqueeze(-1), md.unsqueeze(-1)], dim=-1)
                else:
                    x = torch.cat([xemb, vsum, cnt.unsqueeze(-1)], dim=-1)
                o, h = m.gru(x.unsqueeze(1), h)
                outs.append(m.classifier(o.squeeze(1)))
                h = h.detach()
            return torch.cat(outs, 0), {"n_arrivals": int(len(oo)), "visual_rows_read": int(len(oo))}
        if method in (5, 6):
            m = models[5]; core = m.core
            sched = own_schedule(delays); oo = sched["origins"]; aa = sched["arrivals"]
            state = {"h": torch.zeros((1, 1, 128), dtype=torch.float32, device=device),
                     "m": torch.zeros((128,), dtype=torch.float32, device=device),
                     "P_prev": torch.tensor(0.0, dtype=torch.float64, device=device),
                     "pending": {}, "pending_arrival": {}, "start": 0}
            outs = []
            for a in range(0, T, chunk):
                b = min(T, a + chunk); L = b - a
                lo = int(np.searchsorted(aa, a, side="left")); hi = int(np.searchsorted(aa, b, side="left"))
                o_arr = oo[lo:hi]; t_loc = (aa[lo:hi] - a).astype(np.int64)
                pa = dict(state["pending_arrival"])
                for s in range(a, b):
                    ds = int(delays[s])
                    if ds >= 0 and b <= s + ds < T:
                        pa[int(s)] = int(s + ds)
                state["pending_arrival"] = pa; state["start"] = a
                def vis_get(origins_np):
                    idx = torch.as_tensor(np.asarray(origins_np, dtype=np.int64), dtype=torch.long, device=device)
                    return m.visual_proj(visual.index_select(0, idx).to(device))
                xemb = m.inertial_proj(inertial[a:b].to(device))
                lg, ns, aux = own_correctable_chunk(core, xemb, vis_get, o_arr, t_loc, state,
                                                    transport=(method == 5))
                outs.append(lg)
                pending = dict(ns["pending"])
                for s in range(a, b):
                    ds = int(delays[s])
                    if ds >= 0 and b <= s + ds < T:
                        pending[int(s)] = (aux["cseq"][s - a].detach().clone(),
                                           aux["Pseq"][s - a].detach().clone())
                ns["pending"] = pending; ns["pending_arrival"] = pa
                state = ns
            return torch.cat(outs, 0), {"n_arrivals": int(len(oo)), "visual_rows_read": int(len(oo))}
        if method == 7:
            m = models[5]; core = m.core
            sched = own_schedule(delays); oo = sched["origins"]
            # independent causal c/a/P and delivered-only b, delayed baseline + last 8 recent
            h = torch.zeros((1, 1, 128), dtype=torch.float32, device=device)
            c_parts = []; P_parts = []; P_prev = torch.tensor(0.0, dtype=torch.float64, device=device)
            for a in range(0, T, chunk):
                b = min(T, a + chunk)
                x = m.inertial_proj(inertial[a:b].to(device))
                o, hnew = core.gru(x.unsqueeze(1), h)
                cchunk = o.squeeze(1)
                achunk = 0.01 + 0.98 * torch.sigmoid(core.wa(cchunk)).squeeze(-1)
                Pchunk = P_prev + torch.cumsum(torch.log(achunk).to(torch.float64), 0)
                c_parts.append(cchunk); P_parts.append(Pchunk); h = hnew.detach(); P_prev = Pchunk[-1].detach()
            c_all = torch.cat(c_parts, 0); P_all = torch.cat(P_parts, 0)
            a_all = 0.01 + 0.98 * torch.sigmoid(core.wa(c_all)).squeeze(-1)
            bdel = torch.zeros((T, 128), dtype=torch.float32, device=device)
            if len(oo):
                oi = torch.as_tensor(oo, dtype=torch.long, device=device)
                vemb = m.visual_proj(visual.index_select(0, torch.as_tensor(oo, dtype=torch.long)).to(device))
                bvals = torch.tanh(core.wb(torch.cat([c_all.index_select(0, oi), vemb], dim=-1)))
                bdel = bdel.index_copy(0, oi, bvals)
            cbase = torch.zeros((T, 128), dtype=torch.float32, device=device)
            if T > 8:
                fac = torch.exp(P_all[8:] - P_all[:T - 8]).to(torch.float32)
                cbase[8:] = bdel[:T - 8] * fac.unsqueeze(-1)
            mp = []; mprev = torch.zeros((128,), dtype=torch.float32, device=device)
            for a in range(0, T, chunk):
                b = min(T, a + chunk)
                mc = own_scan(a_all[a:b], cbase[a:b], mprev)
                mp.append(mc); mprev = mc[-1]
            m7 = torch.cat(mp, 0)
            for k in range(8):
                if T <= k:
                    continue
                tidx = torch.arange(k, T, dtype=torch.long, device=device)
                sidx = tidx - k
                ds = torch.as_tensor(np.asarray(delays[sidx.detach().cpu().numpy()]), dtype=torch.long, device=device)
                mask = ds <= k
                if bool(mask.any()):
                    st = tidx[mask]; ss = sidx[mask]
                    fac = torch.exp(P_all.index_select(0, st) - P_all.index_select(0, ss)).to(torch.float32)
                    corr = bdel.index_select(0, ss) * fac.unsqueeze(-1)
                    m7 = m7.index_copy(0, st, m7.index_select(0, st) + corr)
            logits = core.wo(torch.cat([c_all, m7], dim=-1))
            return logits, {"n_arrivals": int(len(oo)), "visual_rows_read": int(len(oo))}


def own_metrics(logits, labels):
    x = np.asarray(logits, dtype=np.float64); y = np.asarray(labels, dtype=np.int64)
    m = np.max(x, axis=1, keepdims=True); z = x - m
    logp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
    ce = float(-np.mean(logp[np.arange(y.shape[0]), y]))
    pred = np.argmax(x, axis=1); acc = float(np.mean(pred == y))
    cm = np.zeros((19, 19), dtype=np.int64); np.add.at(cm, (y, pred), 1)
    def mf(cids):
        vals = []
        for c in cids:
            tp = float(cm[c, c]); fp = float(cm[:, c].sum() - tp); fn = float(cm[c, :].sum() - tp)
            den = 2 * tp + fp + fn; vals.append(2 * tp / den if den > 0 else 0.0)
        return float(np.mean(vals))
    out = {"ce": ce, "accuracy": acc, "macro_f1_19": mf(range(19)),
           "foreground_macro_f1_18": mf(range(1, 19)), "n_rows": int(y.size)}
    tr = np.zeros(y.shape[0], dtype=bool)
    if y.size > 1:
        tr[1:] = y[1:] != y[:-1]
    out["transition_n_rows"] = int(tr.sum())
    if bool(tr.any()):
        xt = x[tr]; yt = y[tr]
        mt = np.max(xt, axis=1, keepdims=True); zt = xt - mt
        lp = zt - np.log(np.sum(np.exp(zt), axis=1, keepdims=True))
        p2 = np.argmax(xt, axis=1)
        cm2 = np.zeros((19, 19), dtype=np.int64); np.add.at(cm2, (yt, p2), 1)
        vals = []
        for c in range(19):
            tp = float(cm2[c, c]); fp = float(cm2[:, c].sum() - tp); fn = float(cm2[c, :].sum() - tp)
            den = 2 * tp + fp + fn; vals.append(2 * tp / den if den > 0 else 0.0)
        out["transition_f1"] = float(np.mean(vals))
        out["transition_accuracy"] = float(np.mean(p2 == yt))
        out["transition_ce"] = float(-np.mean(lp[np.arange(yt.shape[0]), yt]))
    else:
        out["transition_f1"] = None; out["transition_accuracy"] = None; out["transition_ce"] = None
    return out


def own_trace_sha(delays):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(delays, dtype=np.int64)).tobytes()).hexdigest()
