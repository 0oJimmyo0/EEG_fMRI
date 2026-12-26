#!/usr/bin/env python3
"""Independent PB-ASY1R verification core.

No imports from production pbasy/pbasy1/pbasy1r model/recurrence/metric modules.
Implements independent architectures M2-M5, R1-R6, delay traces/schedules,
online correction, bounded-suffix chronological replay, literal full-prefix
replay, metrics, bootstrap and timing aggregation helpers.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion"
PUBLIC = os.path.join(REPO_ROOT, "acmmm", "paper_b")
PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbasy1r"
PRIVATE_OLD = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbasy"
PBN3C_STD = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3c/standardized"
PBN3A_ANN = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3a/annotations/60fps/wear_split_1.json"
PROTOCOL_PATH = os.path.join(PUBLIC, "pbasy1r", "CMJ_PBASY1R_PROTOCOL_FROZEN.json")
PROTOCOL_SHA = "b2a5753e2353d20d8421490645fdf20886c775667b4f9fbbe6e665588d8a2c6a"
OLD_PROTOCOL_SHA = "8260604a1549ca76a9104708468df55e5c46cfcebe11fc61dd51ce3b01f223a5"
SEEDS = [42, 1027, 3407, 67, 666]
GROUPS = {"G0": ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"],
          "G1": ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
          "G2": ["sbj_3", "sbj_7", "sbj_11", "sbj_15"],
          "G3": ["sbj_4", "sbj_8", "sbj_12", "sbj_16"]}
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
EXPECTED_T = {1: 5554, 2: 7126, 3: 8340, 4: 6381, 5: 4299, 6: 5005, 7: 5704, 8: 4988, 9: 4330,
              10: 7968, 11: 4442, 12: 6538, 13: 7954, 14: 6400, 15: 5204, 16: 7018, 17: 6180}
ARMS = ["M2", "M3", "M4", "M5", "R1", "R2", "R3", "R4", "R5", "R6"]
ARM_REGIMES = {a: list(REGIMES) for a in ["M2", "M3", "M4", "M5", "R1", "R2", "R3"]}
ARM_REGIMES.update({"R4": ["fixed0"], "R5": ["fixed0"], "R6": ["fixed0"]})
NEW_ARMS = ["R1", "R2", "R3", "R4", "R5", "R6"]
OLD_ARM_METHOD = {"M2": 2, "M3": 3, "M4": 4, "M5": 5}
PARAM_COUNTS = {"M2": 490387, "M3": 490771, "M4": 491155, "M5": 476692,
                "R1": 507668, "R2": 524052, "R3": 507923,
                "R4": 476692, "R5": 524052, "R6": 491155}
HIDDEN = 128; NUM_CLASSES = 19
D_MAX = 8; RING = 9
PENDING_ENTRY_BYTES = HIDDEN * 4 + 8  # 520
ONLINE_CACHE_OVERHEAD_BYTES = 8 * PENDING_ENTRY_BYTES  # 4160
BOUNDED_CACHE_OVERHEAD_BYTES = RING * HIDDEN * 4 * 3 + RING * 4 + RING * 8 + RING + 8 * PENDING_ENTRY_BYTES
BOUNDED_FIXED_MEASURED_BYTES = (RING * HIDDEN * 4 * 3 + RING * 4 + RING * 8 + RING
                                + RING * 8 + HIDDEN * 4 + 8)
TOL_F32_ATOL = 1e-5; TOL_F32_RTOL = 1e-4
TOL_F64_METRIC = 1e-10


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def pnum(p: str) -> int:
    return int(p.split("_")[1])


# ---------------- Independent architecture definitions ----------------
class OwnProj(nn.Sequential):
    def __init__(self, din, dout=128):
        super().__init__(nn.Linear(din, dout, bias=True), nn.ReLU(),
                         nn.LayerNorm(dout, eps=1e-5, elementwise_affine=True))


class OwnReadoutR1(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_c = nn.LayerNorm(HIDDEN, eps=1e-5, elementwise_affine=True)
        self.ln_m = nn.LayerNorm(HIDDEN, eps=1e-5, elementwise_affine=True)
        self.fc1 = nn.Linear(2 * HIDDEN, 128, bias=True)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(128, NUM_CLASSES, bias=True)

    def forward(self, x):
        c = x[..., :HIDDEN]; m = x[..., HIDDEN:]
        u = self.ln_c(c); v = self.ln_m(m)
        return self.fc2(self.gelu(self.fc1(torch.cat([u, v], dim=-1))))


class OwnReadoutR2(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_c = nn.LayerNorm(HIDDEN, eps=1e-5, elementwise_affine=True)
        self.ln_m = nn.LayerNorm(HIDDEN, eps=1e-5, elementwise_affine=True)
        self.fc1 = nn.Linear(3 * HIDDEN, 128, bias=True)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(128, NUM_CLASSES, bias=True)

    def forward(self, x):
        c = x[..., :HIDDEN]; m = x[..., HIDDEN:]
        u = self.ln_c(c); v = self.ln_m(m)
        return self.fc2(self.gelu(self.fc1(torch.cat([u, v, u * v], dim=-1))))


class OwnReadoutR3(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(HIDDEN, eps=1e-5, elementwise_affine=True)
        self.fc1 = nn.Linear(HIDDEN, 128, bias=True)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(128, NUM_CLASSES, bias=True)

    def forward(self, h):
        return self.fc2(self.gelu(self.fc1(self.ln(h))))


class OwnCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(HIDDEN, HIDDEN, num_layers=1, bias=True, batch_first=False)
        self.wa = nn.Linear(HIDDEN, 1, bias=True)
        self.wb = nn.Linear(2 * HIDDEN, HIDDEN, bias=True)
        self.wo = nn.Linear(2 * HIDDEN, NUM_CLASSES, bias=True)


class OwnM2(nn.Module):
    def __init__(self):
        super().__init__()
        self.inertial_proj = OwnProj(600); self.visual_proj = OwnProj(2048)
        self.gru = nn.GRU(2 * HIDDEN, HIDDEN, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(HIDDEN, NUM_CLASSES, bias=True)


class OwnM34(nn.Module):
    def __init__(self, delay_conditioned: bool):
        super().__init__()
        self.delay_conditioned = bool(delay_conditioned)
        self.inertial_proj = OwnProj(600); self.visual_proj = OwnProj(2048)
        inp = 2 * HIDDEN + 1 + (1 if self.delay_conditioned else 0)
        self.gru = nn.GRU(inp, HIDDEN, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(HIDDEN, NUM_CLASSES, bias=True)


class OwnR3(nn.Module):
    def __init__(self):
        super().__init__()
        self.delay_conditioned = True
        self.inertial_proj = OwnProj(600); self.visual_proj = OwnProj(2048)
        self.gru = nn.GRU(2 * HIDDEN + 2, HIDDEN, num_layers=1, bias=True, batch_first=False)
        self.classifier = OwnReadoutR3()


class OwnCorrectable(nn.Module):
    def __init__(self, readout: str):
        super().__init__()
        self.inertial_proj = OwnProj(600); self.visual_proj = OwnProj(2048)
        self.core = OwnCore()
        if readout == "R1":
            self.core.wo = OwnReadoutR1()
        elif readout == "R2":
            self.core.wo = OwnReadoutR2()


def own_build_arch(arm: str) -> nn.Module:
    if arm == "M2": return OwnM2()
    if arm == "M3": return OwnM34(False)
    if arm == "M4": return OwnM34(True)
    if arm == "M5": return OwnCorrectable("M5")
    if arm == "R1": return OwnCorrectable("R1")
    if arm == "R2": return OwnCorrectable("R2")
    if arm == "R3": return OwnR3()
    if arm == "R4": return OwnCorrectable("M5")
    if arm == "R5": return OwnCorrectable("R2")
    if arm == "R6": return OwnM34(True)
    raise ValueError(arm)


def own_param_count(arm: str) -> int:
    return int(sum(p.numel() for p in own_build_arch(arm).parameters()))


def own_checkpoint_path(arm: str, rotation: int, seed: int) -> str:
    if arm in OLD_ARM_METHOD:
        return os.path.join(PRIVATE_OLD, "checkpoints",
                            f"method{OLD_ARM_METHOD[arm]}_rotation{int(rotation)}_seed{int(seed)}.pt")
    return os.path.join(PRIVATE, "checkpoints", f"{arm}_rotation{int(rotation)}_seed{int(seed)}.pt")


def own_build_load(arm: str, rotation: int, seed: int, device):
    path = own_checkpoint_path(arm, rotation, seed)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = own_build_arch(arm)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m.to(device), ck


# ---------------- Data / labels / traces (independent loading) ----------------
_ANN = None
_LAB_CACHE = {}
_FEAT_CACHE = {}


def own_labels(participant: str, T: int) -> np.ndarray:
    global _ANN
    if participant not in _LAB_CACHE:
        if _ANN is None:
            _ANN = json.load(open(PBN3A_ANN, "r", encoding="utf-8"))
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
        _LAB_CACHE[participant] = out
    return _LAB_CACHE[participant]


def own_load_features(rotation: int, participant: str):
    key = (int(rotation), participant)
    if key not in _FEAT_CACHE:
        inert = np.load(os.path.join(PBN3C_STD, f"rotation{int(rotation)}", f"{participant}_inertial.npy"),
                        allow_pickle=False)
        vis = np.load(os.path.join(PBN3C_STD, f"rotation{int(rotation)}", f"{participant}_visual.npy"),
                      allow_pickle=False)
        _FEAT_CACHE[key] = (torch.as_tensor(np.asarray(inert, dtype=np.float32)),
                            torch.as_tensor(np.asarray(vis, dtype=np.float32)))
    inert, vis = _FEAT_CACHE[key]
    T = int(inert.shape[0])
    return inert, vis, own_labels(participant, T), T


def own_trace(regime: str, rotation: int, participant: str, T: int) -> np.ndarray:
    T = int(T)
    if regime.startswith("fixed"):
        d = int(regime[5:])
        if d not in (0, 1, 2, 4, 8):
            raise ValueError(regime)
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


def own_training_trace(seed: int, rotation: int, epoch: int, participant: str, T: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([9100, int(seed), int(rotation), int(epoch), pnum(participant)])))
    return rng.integers(0, 9, size=int(T)).astype(np.int64)


def own_schedule(delays: np.ndarray) -> dict:
    d = np.asarray(delays, dtype=np.int64); T = int(d.shape[0])
    origins = []; arrivals = []
    for s in range(T):
        ds = int(d[s])
        if ds >= 0:
            at = s + ds
            if at < T:
                origins.append(s); arrivals.append(at)
    origins = np.asarray(origins, dtype=np.int64); arrivals = np.asarray(arrivals, dtype=np.int64)
    if origins.size:
        order = np.lexsort((origins, arrivals)); origins = origins[order]; arrivals = arrivals[order]
    counts = np.zeros(T, dtype=np.int64)
    if arrivals.size:
        np.add.at(counts, arrivals, 1)
    return {"origins": origins, "arrivals": arrivals, "counts": counts, "T": T,
            "n_arrivals": int(origins.size), "n_never": int(T - origins.size)}


def own_trace_sha(delays: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(delays, dtype=np.int64)).tobytes()).hexdigest()


def own_counts_sha(counts: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(counts, dtype=np.int64)).tobytes()).hexdigest()


# ---------------- Independent inference ----------------
def own_scan(a, c, mprev):
    A = a.reshape(-1).clone(); B = c.clone(); L = int(A.shape[0]); step = 1
    while step < L:
        nA = torch.cat([A[:step], A[step:] * A[:-step]], 0)
        nB = torch.cat([B[:step], A[step:].unsqueeze(-1) * B[:-step] + B[step:]], 0)
        A, B = nA, nB; step *= 2
    return A.unsqueeze(-1) * mprev.unsqueeze(0) + B


def own_correctable_chunk(core, x_emb, vis_get, arr_o, arr_t, state, transport=True):
    L = int(x_emb.shape[0]); dev = x_emb.device
    c_out, hnew = core.gru(x_emb.unsqueeze(1), state["h"])
    cseq = c_out.squeeze(1)
    aseq = 0.01 + 0.98 * torch.sigmoid(core.wa(cseq)).squeeze(-1)
    P_PREV = state["P_prev"]
    Pseq = P_PREV + torch.cumsum(torch.log(aseq).to(torch.float64), 0)
    N = len(arr_o)
    cinj = torch.zeros((L, HIDDEN), dtype=x_emb.dtype, device=dev)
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
    pa = state["pending_arrival"]
    for s, ent in state["pending"].items():
        if s in consumed:
            continue
        if pa.get(s, 10 ** 18) >= new_state["start"]:
            new_state["pending"][s] = ent
    return logits, new_state, {"cseq": cseq, "Pseq": Pseq, "aseq": aseq, "mseq": mseq}


def own_correctable_infer(model, inertial, visual, delays, device, chunk=128, transport=True):
    T = int(inertial.shape[0])
    sched = own_schedule(delays); oo = sched["origins"]; aa = sched["arrivals"]
    state = {"h": torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=device),
             "m": torch.zeros((HIDDEN,), dtype=torch.float32, device=device),
             "P_prev": torch.tensor(0.0, dtype=torch.float64, device=device),
             "pending": {}, "pending_arrival": {}, "start": 0}
    outs = []
    with torch.no_grad():
        for a in range(0, T, chunk):
            b = min(T, a + chunk)
            lo = int(np.searchsorted(aa, a, side="left")); hi = int(np.searchsorted(aa, b, side="left"))
            o_arr = oo[lo:hi]; t_loc = (aa[lo:hi] - a).astype(np.int64)
            pa = dict(state["pending_arrival"])
            for s in range(a, b):
                ds = int(delays[s])
                if ds >= 0 and b <= s + ds < T:
                    pa[int(s)] = int(s + ds)
            state["pending_arrival"] = pa; state["start"] = a

            def vis_get(origins_np, _vis=visual, _model=model):
                idx = torch.as_tensor(np.asarray(origins_np, dtype=np.int64), dtype=torch.long)
                return _model.visual_proj(_vis.index_select(0, idx).to(device))

            xemb = model.inertial_proj(inertial[a:b].to(device))
            lg, ns, aux = own_correctable_chunk(model.core, xemb, vis_get, o_arr, t_loc, state,
                                                transport=transport)
            outs.append(lg)
            pending = dict(ns["pending"])
            for s in range(a, b):
                ds = int(delays[s])
                if ds >= 0 and b <= s + ds < T:
                    pending[int(s)] = (aux["cseq"][s - a].detach().clone(),
                                       aux["Pseq"][s - a].detach().clone())
            ns["pending"] = pending; ns["pending_arrival"] = pa
            state = ns
    logits = torch.cat(outs, 0) if outs else torch.zeros((0, NUM_CLASSES), device=device)
    return logits, {"n_arrivals": int(len(oo)), "visual_rows_read": int(len(oo))}


def own_arrival_infer(model, inertial, visual, delays, device, chunk=128):
    T = int(inertial.shape[0]); sched = own_schedule(delays)
    oo = sched["origins"]; aa = sched["arrivals"]
    outs = []; h = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=device)
    with torch.no_grad():
        for a in range(0, T, chunk):
            b = min(T, a + chunk); L = b - a
            lo = int(np.searchsorted(aa, a, side="left")); hi = int(np.searchsorted(aa, b, side="left"))
            o_arr = oo[lo:hi]; t_loc = aa[lo:hi] - a; d_arr = aa[lo:hi] - oo[lo:hi]
            xemb = model.inertial_proj(inertial[a:b].to(device))
            vsum = torch.zeros((L, HIDDEN), dtype=torch.float32, device=device)
            cnt = torch.zeros((L,), dtype=torch.float32, device=device)
            dsum = torch.zeros((L,), dtype=torch.float32, device=device)
            if len(o_arr):
                vraw = visual[torch.as_tensor(o_arr, dtype=torch.long)].to(device)
                vemb = model.visual_proj(vraw)
                ti = torch.as_tensor(t_loc, dtype=torch.long, device=device)
                vsum = vsum.index_add(0, ti, vemb)
                cnt = cnt.index_add(0, ti, torch.ones((len(o_arr),), dtype=torch.float32, device=device))
                dsum = dsum.index_add(0, ti, torch.as_tensor(d_arr, dtype=torch.float32, device=device))
            if model.delay_conditioned:
                md = torch.where(cnt > 0, dsum / torch.clamp(cnt, min=1.0), torch.zeros_like(cnt)) / 8.0
                x = torch.cat([xemb, vsum, cnt.unsqueeze(-1), md.unsqueeze(-1)], dim=-1)
            else:
                x = torch.cat([xemb, vsum, cnt.unsqueeze(-1)], dim=-1)
            o, hnew = model.gru(x.unsqueeze(1), h)
            outs.append(model.classifier(o.squeeze(1)))
            h = hnew.detach()
    logits = torch.cat(outs, 0) if outs else torch.zeros((0, NUM_CLASSES), device=device)
    return logits, {"n_arrivals": int(len(oo)), "visual_rows_read": int(len(oo))}


def own_sync_infer(model, inertial, visual, device, chunk=128):
    T = int(inertial.shape[0]); outs = []
    h = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=device)
    with torch.no_grad():
        for a in range(0, T, chunk):
            b = min(T, a + chunk)
            x = torch.cat([model.inertial_proj(inertial[a:b].to(device)),
                           model.visual_proj(visual[a:b].to(device))], dim=-1)
            o, hnew = model.gru(x.unsqueeze(1), h)
            outs.append(model.classifier(o.squeeze(1)))
            h = hnew.detach()
    return torch.cat(outs, 0), {"n_arrivals": T, "visual_rows_read": T}


def own_infer(arm: str, models: dict, inertial, visual, delays, device, chunk=128):
    if arm == "M2":
        return own_sync_infer(models[arm], inertial, visual, device, chunk)
    if arm in ("M3", "M4", "R3", "R6"):
        return own_arrival_infer(models[arm], inertial, visual, delays, device, chunk)
    if arm in ("M5", "R1", "R2", "R4", "R5"):
        return own_correctable_infer(models[arm], inertial, visual, delays, device, chunk, transport=True)
    raise ValueError(arm)


# ---------------- Independent bounded-suffix and literal replay ----------------
def own_bounded_replay(model, inertial, visual, delays, device, tracker=None):
    d = np.asarray(delays, dtype=np.int64); T = int(d.shape[0])
    if T and int(d.max()) > D_MAX:
        raise ValueError("delay exceeds bound")
    arr_by = [[] for _ in range(T)]
    n_arr = 0
    for s in range(T):
        ds = int(d[s])
        if ds >= 0 and s + ds < T:
            arr_by[s + ds].append(s); n_arr += 1
    core = model.core
    h = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=device)
    P = torch.tensor(0.0, dtype=torch.float64, device=device)
    S = torch.zeros((RING, HIDDEN), dtype=torch.float32, device=device)
    cr = torch.zeros((RING, HIDDEN), dtype=torch.float32, device=device)
    ar = torch.zeros((RING,), dtype=torch.float32, device=device)
    pr = torch.zeros((RING,), dtype=torch.float64, device=device)
    br = torch.zeros((RING, HIDDEN), dtype=torch.float32, device=device)
    deliv = torch.zeros((RING,), dtype=torch.bool, device=device)
    rid = torch.full((RING,), -1, dtype=torch.long, device=device)
    pending = {}
    max_pending = 0
    replayed = np.zeros(T, dtype=np.int64)
    outs = []
    vis_read = 0
    with torch.no_grad():
        for t in range(T):
            x = model.inertial_proj(inertial[t:t + 1].to(device)).view(1, 1, HIDDEN)
            out, hnew = core.gru(x, h)
            c_t = out.view(HIDDEN)
            a_t = 0.01 + 0.98 * torch.sigmoid(core.wa(c_t.view(1, HIDDEN))).view(())
            P_t = P + torch.log(a_t.to(torch.float64))
            sl = t % RING
            cr[sl] = c_t; ar[sl] = a_t; pr[sl] = P_t; br[sl] = 0
            deliv[sl] = False; rid[sl] = t
            arr_s = arr_by[t]
            if arr_s:
                if tracker is not None:
                    tracker(list(arr_s), t)
                vis_read += len(arr_s)
                vraw = visual[torch.as_tensor(arr_s, dtype=torch.long)].to(device)
                vemb = model.visual_proj(vraw)
                cl = []; pl = []
                for s in arr_s:
                    if s == t:
                        cl.append(c_t); pl.append(P_t)
                    else:
                        if s not in pending:
                            raise RuntimeError("pending missing")
                        cs, pv = pending[s]
                        cl.append(cs); pl.append(pv)
                        del pending[s]
                ca = torch.stack(cl, 0); pa = torch.stack(pl, 0)
                bv = torch.tanh(core.wb(torch.cat([ca, vemb], dim=-1)))
                for j, s in enumerate(arr_s):
                    bs = s % RING
                    br[bs] = bv[j].detach(); deliv[bs] = True
                s_min = int(arr_s[0])
                m = S[s_min % RING].clone()
                for u in range(s_min, t + 1):
                    us = u % RING
                    if int(rid[us]) != u:
                        raise RuntimeError("ring row mismatch")
                    m = ar[us] * m
                    if bool(deliv[us].item()):
                        m = m + br[us]
                    if u < t:
                        S[(u + 1) % RING] = m
                S[(t + 1) % RING] = m
                replayed[t] = t - s_min + 1
            else:
                m = ar[sl] * S[sl]
                S[(t + 1) % RING] = m
                replayed[t] = 1
            lg = core.wo(torch.cat([c_t, m], dim=-1)).reshape(NUM_CLASSES)
            outs.append(lg)
            if int(d[t]) > 0:
                pending[t] = (c_t.detach().clone(), P_t.detach().clone())
            max_pending = max(max_pending, len(pending))
            if len(pending) > D_MAX:
                raise RuntimeError("pending bound exceeded")
            h = hnew.detach(); P = P_t.detach()
    logits = torch.stack(outs, 0) if outs else torch.zeros((0, NUM_CLASSES), device=device)
    sched = own_schedule(d)
    return {
        "logits": logits,
        "n_arrivals": int(n_arr), "visual_rows_read": int(vis_read),
        "max_pending": int(max_pending), "replayed_rows": replayed,
        "replayed_total": int(replayed.sum()), "replayed_mean": float(replayed.mean()) if T else 0.0,
        "replayed_max": int(replayed.max()) if T else 0,
        "counts_sha": own_counts_sha(sched["counts"]),
        "trace_sha": own_trace_sha(d),
    }


def own_causal_states(model, inertial, device, chunk=128):
    T = int(inertial.shape[0]); core = model.core
    c_parts = []; P_parts = []
    h = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=device)
    P_prev = torch.tensor(0.0, dtype=torch.float64, device=device)
    with torch.no_grad():
        for a in range(0, T, chunk):
            b = min(T, a + chunk)
            x = model.inertial_proj(inertial[a:b].to(device))
            o, hnew = core.gru(x.unsqueeze(1), h)
            c = o.squeeze(1)
            ac = 0.01 + 0.98 * torch.sigmoid(core.wa(c)).squeeze(-1)
            Pc = P_prev + torch.cumsum(torch.log(ac).to(torch.float64), 0)
            c_parts.append(c); P_parts.append(Pc)
            h = hnew.detach(); P_prev = Pc[-1].detach()
    c_all = torch.cat(c_parts, 0); P_all = torch.cat(P_parts, 0)
    a_all = 0.01 + 0.98 * torch.sigmoid(core.wa(c_all)).squeeze(-1)
    return c_all, a_all, P_all


def own_literal_replay_deadlines(model, inertial, visual, delays, deadlines, device,
                                 causal=None, tracker=None):
    """Literal full-prefix chronological replay from row 0 at requested deadlines."""
    d = np.asarray(delays, dtype=np.int64); T = int(d.shape[0])
    if causal is None:
        causal = own_causal_states(model, inertial, device)
    c_all, a_all, P_all = causal
    core = model.core
    outputs = {}
    with torch.no_grad():
        for Td in sorted(set(int(x) for x in deadlines)):
            if Td < 0 or Td >= T:
                continue
            avail = [s for s in range(Td + 1)
                     if int(d[s]) >= 0 and s + int(d[s]) <= Td]
            if tracker is not None:
                tracker(avail, Td)
            bmat = torch.zeros((Td + 1, HIDDEN), dtype=torch.float32, device=device)
            if avail:
                if len(avail) > 1:
                    vraw = visual[torch.as_tensor(avail, dtype=torch.long)].to(device)
                else:
                    vraw = visual[avail[0]:avail[0] + 1].to(device)
                vemb = model.visual_proj(vraw)
                idx = torch.as_tensor(avail, dtype=torch.long, device=device)
                bvals = torch.tanh(core.wb(torch.cat([c_all.index_select(0, idx), vemb], dim=-1)))
                bmat.index_copy_(0, idx, bvals)
            mseq = own_scan(a_all[:Td + 1], bmat, torch.zeros((HIDDEN,), dtype=torch.float32, device=device))
            mT = mseq[-1]
            lg = core.wo(torch.cat([c_all[Td], mT], dim=-1)).reshape(NUM_CLASSES)
            outputs[Td] = lg
    return outputs


# ---------------- Independent metrics / bootstrap ----------------
def own_metrics(logits, labels, with_transition=True):
    x = np.asarray(logits, dtype=np.float64); y = np.asarray(labels, dtype=np.int64)
    if x.ndim != 2 or x.shape[1] != 19 or x.shape[0] != y.shape[0] or y.size == 0:
        raise ValueError("invalid logits/labels")
    m = np.max(x, axis=1, keepdims=True); z = x - m
    logp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
    ce = float(-np.mean(logp[np.arange(y.shape[0]), y], dtype=np.float64))
    pred = np.argmax(x, axis=1); acc = float(np.mean(pred == y))
    cm = np.zeros((19, 19), dtype=np.int64); np.add.at(cm, (y, pred), 1)

    def mf(cids):
        vals = []
        for c in cids:
            tp = float(cm[c, c]); fp = float(cm[:, c].sum() - tp); fn = float(cm[c, :].sum() - tp)
            den = 2 * tp + fp + fn
            vals.append(2 * tp / den if den > 0 else 0.0)
        return float(np.mean(vals))

    out = {"ce": ce, "accuracy": acc, "macro_f1_19": mf(range(19)),
           "foreground_macro_f1_18": mf(range(1, 19)), "n_rows": int(y.size)}
    if not with_transition:
        return out
    tr = np.zeros(y.shape[0], dtype=bool)
    if y.size > 1:
        tr[1:] = y[1:] != y[:-1]
    out["transition_n_rows"] = int(tr.sum())
    if bool(tr.any()):
        xt = x[tr]; yt = y[tr]
        mt = np.max(xt, axis=1, keepdims=True); zt = xt - mt
        lp = zt - np.log(np.sum(np.exp(zt), axis=1, keepdims=True))
        pt = np.argmax(xt, axis=1)
        cm2 = np.zeros((19, 19), dtype=np.int64); np.add.at(cm2, (yt, pt), 1)
        vals = []
        for c in range(19):
            tp = float(cm2[c, c]); fp = float(cm2[:, c].sum() - tp); fn = float(cm2[c, :].sum() - tp)
            den = 2 * tp + fp + fn
            vals.append(2 * tp / den if den > 0 else 0.0)
        out["transition_f1"] = float(np.mean(vals))
        out["transition_accuracy"] = float(np.mean(pt == yt))
        out["transition_ce"] = float(-np.mean(lp[np.arange(yt.shape[0]), yt]))
    else:
        out["transition_f1"] = None; out["transition_accuracy"] = None; out["transition_ce"] = None
    return out


def own_bootstrap_indices(n=17, draws=10000, seed=42):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed)]))).integers(
        0, int(n), size=(int(draws), int(n)))


def own_bootstrap_ci(vals, idx):
    v = np.asarray(vals, dtype=np.float64).reshape(-1)
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5], method="linear")
    return float(lo), float(hi)


def own_quantiles_ms(lat_seconds):
    a = np.asarray(lat_seconds, dtype=np.float64) * 1000.0
    return {"mean_ms": float(np.mean(a)),
            "p50_ms": float(np.percentile(a, 50, method="linear")),
            "p95_ms": float(np.percentile(a, 95, method="linear")),
            "p99_ms": float(np.percentile(a, 99, method="linear"))}
