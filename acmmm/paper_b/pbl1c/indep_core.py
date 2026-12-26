#!/usr/bin/env python3
"""PB-L1C independent verification core.

No imports from production PB-L1 policy/replay/metrics modules or frozen
PB-N3B/C/D modules.  Independently implements data/label loading, frozen
backbone forward, periodic schedule/age semantics, matched P+/P- episodes,
Delta, nested features A/B/C, policy prediction/actions, metrics, AUROC and
bootstrap.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib
import json
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion"
PBL1_PUBLIC = os.path.join(REPO, "acmmm", "paper_b", "pbl1")
PBL1_PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbl1"
PBN3C_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3c"
PBN3D_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3d"
PBN3A_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3a"
ANNOTATION = os.path.join(PBN3A_ROOT, "annotations", "60fps", "wear_split_1.json")
CKPT_ROOT = os.path.join(PBN3C_ROOT, "models")
STD_ROOT = os.path.join(PBN3C_ROOT, "standardized")
REF_PARAMS = os.path.join(PBN3D_ROOT, "reference_policy_params.json")
HIST_METRICS_ROOT = os.path.join(PBN3D_ROOT, "metrics")
PROTOCOL_PATH = os.path.join(PBL1_PUBLIC, "CMJ_PBL1_PROTOCOL_FROZEN.json")
PROTOCOL_SHA = "1d18eea1c7894af9e91994349147269b69055a116010211dc9dca104ac3eb901"
SEEDS = [2027, 2028, 2029]
KS = [10, 5]
FIT_SEEDS = [42, 1027, 3407, 67, 666]
NUM_CLASSES = 19
ATOL_F32 = 1e-6
RTOL_F32 = 1e-5
ATOL_F64 = 1e-10
EXPECTED_CKPT_SHA = {
    "rotation0_seed2027.pt": "b54cb6e3a90b442830a6b10568f2a38ec656bbc2be8d52ae3ea33ac171b2ba85",
    "rotation0_seed2028.pt": "761845c299beacb6e8d68b7fd491e5bcec5f7806aabcfc432d16b711d9d62f97",
    "rotation0_seed2029.pt": "17078aa79ccaa230265168f9a2066e80f0d4b9ec5eed23210bfeccb6bd8b1ea9",
    "rotation1_seed2027.pt": "5922823b5440905dcb5259f5e8ce1ef5ae060fd6438ea39a707bdbecddf44a86",
    "rotation1_seed2028.pt": "4c2cf5461180d3a3c0084256db22d5c4ee9302332b97c94c4a9684d92d9647e7",
    "rotation1_seed2029.pt": "0c4a5a557c45526c8f3e5c6213df8ebf75eabd3008f1cf186869ee34f3d67521",
    "rotation2_seed2027.pt": "8366b079269b50462b8236422e91dab70b7c38479c650b07643b71e9e7882449",
    "rotation2_seed2028.pt": "fe4946e51a3f600215b6eac2f0ce7994796ae9364842beac803217e0c252c2e5",
    "rotation2_seed2029.pt": "672183ab68174507a8464eb923b1d03b34227cfb6d8ddd0bc4997fdfe27d438a",
    "rotation3_seed2027.pt": "10f0a5dcbc75177b541465ea28117eec6abbb2c935cfe3b61dfdbbc3e58e46b3",
    "rotation3_seed2028.pt": "c7196a3febfe245a9df95db17f6f50fe7c94e2ec0f7e76f8f0940c9c97eb63e5",
    "rotation3_seed2029.pt": "caee7d05f4b55460f682c720d678690ddd168d03b7a1fe7194fb6ba48a975b08",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def indep_verify_protocol() -> dict:
    got = sha256_file(PROTOCOL_PATH)
    if got != PROTOCOL_SHA:
        raise RuntimeError("protocol sha mismatch in independent checker")
    with open(PROTOCOL_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def indep_load_protocol_conventions() -> dict:
    p = indep_verify_protocol()
    return p["authoritative_conventions"]["groups"], p["authoritative_conventions"]["rotations"]


def indep_rotations() -> List[dict]:
    groups, rots = indep_load_protocol_conventions()
    out = []
    for r in range(4):
        rr = rots[str(r)]
        out.append({"rotation": r, "evaluation_group": rr["evaluation_group"],
                    "evaluation": list(rr["evaluation"]),
                    "policy_fit_group": rr["policy_fit_group"],
                    "policy_fit": list(rr["policy_fit"]),
                    "backbone_train": sorted(
                        [x for g in groups for x in groups[g]
                         if g not in (rr["evaluation_group"], rr["policy_fit_group"])],
                        key=in_pnum)})
    return out


def in_pnum(p: str) -> int:
    return int(p.split("_")[1])


def indep_checkpoint_hashes() -> dict:
    out = {}
    for fn, exp in EXPECTED_CKPT_SHA.items():
        got = sha256_file(os.path.join(CKPT_ROOT, fn))
        if got != exp:
            raise RuntimeError(f"checkpoint hash mismatch {fn}: {got}")
        out[fn] = got
    return out


class IndepBackbone(nn.Module):
    """Independent implementation of frozen TemporalBackbone architecture."""

    def __init__(self, inertial_dim=600, visual_dim=2048, proj_dim=128, hidden_dim=128, num_classes=19):
        super().__init__()
        self.inertial_dim = int(inertial_dim)
        self.visual_dim = int(visual_dim)
        self.proj_dim = int(proj_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.inertial_proj = nn.Sequential(
            nn.Linear(self.inertial_dim, self.proj_dim, bias=True),
            nn.ReLU(),
            nn.LayerNorm(self.proj_dim, eps=1e-5, elementwise_affine=True),
        )
        self.visual_proj = nn.Sequential(
            nn.Linear(self.visual_dim, self.proj_dim, bias=True),
            nn.ReLU(),
            nn.LayerNorm(self.proj_dim, eps=1e-5, elementwise_affine=True),
        )
        self.gru = nn.GRU(input_size=2 * self.proj_dim + 2, hidden_size=self.hidden_dim,
                          num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(self.hidden_dim, self.num_classes, bias=True)

    def forward(self, inertial, visual, visual_mask, age, hidden=None, return_hidden_seq=False):
        mask_bool = visual_mask.to(torch.bool)
        emb_i = self.inertial_proj(inertial)
        emb_v = torch.zeros(visual_mask.shape + (self.proj_dim,), dtype=inertial.dtype, device=inertial.device)
        if bool(mask_bool.any()):
            emb_v[mask_bool] = self.visual_proj(visual[mask_bool])
        mask_f = mask_bool.to(inertial.dtype).unsqueeze(-1)
        age_f = (age.to(inertial.dtype) / 10.0).unsqueeze(-1)
        gru_in = torch.cat([emb_i, emb_v, mask_f, age_f], dim=-1)
        out, h_n = self.gru(gru_in, hidden)
        logits = self.classifier(out)
        if return_hidden_seq:
            return logits, h_n, out
        return logits, h_n


def indep_load_model(rotation: int, seed: int, device):
    fn = f"rotation{int(rotation)}_seed{int(seed)}.pt"
    got = sha256_file(os.path.join(CKPT_ROOT, fn))
    if got != EXPECTED_CKPT_SHA[fn]:
        raise RuntimeError("checkpoint sha mismatch during load")
    ck = torch.load(os.path.join(CKPT_ROOT, fn), map_location="cpu", weights_only=False)
    model = IndepBackbone(**ck["model_config"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, got


_STD_CACHE = {}


def indep_load_standardized(rotation: int, participant: str, modality: str) -> np.ndarray:
    key = (int(rotation), participant, modality)
    if key in _STD_CACHE:
        return _STD_CACHE[key]
    path = os.path.join(STD_ROOT, f"rotation{int(rotation)}", f"{participant}_{modality}.npy")
    arr = np.load(path, allow_pickle=False)
    if arr.dtype != np.float32:
        raise ValueError("standardized dtype unexpected")
    if arr.ndim != 2 or arr.shape[1] != (600 if modality == "inertial" else 2048):
        raise ValueError("standardized shape unexpected")
    if not np.isfinite(arr).all():
        raise ValueError("nonfinite standardized data")
    _STD_CACHE[key] = arr
    return arr


class IndepAnnotation:
    def __init__(self):
        with open(ANNOTATION, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.label_dict = {str(k): int(v) for k, v in raw["label_dict"].items()}
        self.db = raw["database"]
        self._cache = {}

    def labels(self, participant: str, T: int) -> np.ndarray:
        if participant in self._cache and self._cache[participant].shape[0] == int(T):
            return self._cache[participant]
        entry = self.db[participant]
        intervals = []
        for ann in entry["annotations"]:
            s, e = float(ann["segment"][0]), float(ann["segment"][1])
            cid = int(self.label_dict[str(ann["label"])]) + 1
            intervals.append((s, e, cid))
        mid = 0.5 * np.arange(int(T), dtype=np.float64) + 0.5  # 0.5*t + 0.5 (window 1s,stride0.5)
        out = np.zeros(int(T), dtype=np.int64)
        for i, m in enumerate(mid):
            for s, e, cid in intervals:
                if s <= m < e:
                    out[i] = cid
                    break
        out.setflags(write=False)
        self._cache[participant] = out
        return out


def indep_schedule(T_keep: int, K: int, offset: int) -> dict:
    T_keep = int(T_keep); K = int(K); offset = int(offset)
    B = T_keep // K
    starts = np.array([b * K + offset for b in range(B)], dtype=np.int64)
    age_after = np.full(T_keep, 10, dtype=np.int64)
    last = -1
    mask = np.zeros(T_keep, dtype=np.int64)
    for s in starts:
        mask[int(s)] = 1
    for t in range(T_keep):
        if mask[t] == 1:
            last = t
            age_after[t] = 0
        elif last >= 0:
            age_after[t] = min(10, t - last)
    pre_age = np.empty(B, dtype=np.int64)
    for i, s in enumerate(starts):
        s = int(s)
        pre_age[i] = 10 if s == 0 else int(min(10, int(age_after[s - 1]) + 1))
    lens = np.zeros(B, dtype=np.int64)
    for i, s in enumerate(starts):
        lens[i] = min(K, T_keep - int(s))
    row_grid = starts[:, None] + np.arange(K, dtype=np.int64)[None, :]
    valid = row_grid < T_keep
    return {"T_keep": T_keep, "K": K, "offset": offset, "starts": starts,
            "lengths": lens, "pre_age": pre_age, "age_after": age_after,
            "mask": mask, "row_grid": row_grid, "valid": valid}


def indep_periodic_rollout(model, inertial: np.ndarray, visual: np.ndarray,
                           starts: np.ndarray, age_after: np.ndarray,
                           device, chunk_rows: int = 128):
    """Independent dense periodic rollout from row 0 (batch 1, chunked)."""
    T = int(inertial.shape[0])
    E = int(starts.shape[0])
    starts_set = {int(x): i for i, x in enumerate(starts.tolist())}
    visual_reads = np.ascontiguousarray(visual[starts], dtype=np.float32)
    logits_out = np.zeros((T, 19), dtype=np.float32)
    hseq_out = np.zeros((T, 128), dtype=np.float32)
    hidden = None
    with torch.no_grad():
        for s0 in range(0, T, int(chunk_rows)):
            e0 = min(T, s0 + int(chunk_rows)); L = e0 - s0
            x = torch.as_tensor(np.asarray(inertial[s0:e0], dtype=np.float32), device=device).view(L, 1, 600)
            v = torch.zeros((L, 1, 2048), dtype=torch.float32, device=device)
            m = torch.zeros((L, 1), dtype=torch.float32, device=device)
            for local_i in range(L):
                g = s0 + local_i
                if g in starts_set:
                    v[local_i, 0, :] = torch.as_tensor(visual_reads[starts_set[g]], device=device)
                    m[local_i, 0] = 1.0
            age = torch.as_tensor(np.asarray(age_after[s0:e0], dtype=np.float32), device=device).view(L, 1)
            logits, hidden, out = model(x, v, m, age, hidden, return_hidden_seq=True)
            logits_out[s0:e0] = logits[:, 0, :].detach().cpu().numpy().astype(np.float32)
            hseq_out[s0:e0] = out[:, 0, :].detach().cpu().numpy().astype(np.float32)
    return logits_out, hseq_out


def indep_forward_post_emb(model, emb_i, vis_emb, mask_bool, age, hidden):
    mask_f = mask_bool.to(emb_i.dtype).unsqueeze(-1)
    age_f = (age.to(emb_i.dtype) / 10.0).unsqueeze(-1)
    gru_in = torch.cat([emb_i, vis_emb, mask_f, age_f], dim=-1)
    out, h_n = model.gru(gru_in, hidden)
    logits = model.classifier(out)
    return logits, h_n, out


def indep_log_softmax64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    z = x - m
    lse = np.log(np.sum(np.exp(z), axis=-1, keepdims=True))
    return z - lse


def indep_ts_features(ep_inertial, ep_labels, valid, lp, lm, hp, hm, emb_ep,
                      pre_age) -> dict:
    E, K = valid.shape
    logp_p = indep_log_softmax64(lp)
    logp_m = indep_log_softmax64(lm)
    p = np.exp(logp_p); q = np.exp(logp_m)
    safe = np.where(valid, ep_labels, 0).astype(np.int64)
    cep = -np.take_along_axis(logp_p, safe[..., None], -1)[..., 0]
    cem = -np.take_along_axis(logp_m, safe[..., None], -1)[..., 0]
    delta = np.where(valid, cem - cep, np.nan)
    d_grid = np.broadcast_to(np.arange(K, dtype=np.int64)[None, :], (E, K))
    age_all = d_grid.astype(np.float64)
    hp_ent = -np.sum(np.where(p > 0, p * logp_p, 0.0), axis=-1)
    hm_ent = -np.sum(np.where(q > 0, q * logp_m, 0.0), axis=-1)
    maxp = np.max(p, axis=-1); maxq = np.max(q, axis=-1)
    mix = 0.5 * (p + q)
    lmix = np.log(mix, out=np.full_like(mix, -np.inf), where=mix > 0)
    js = 0.5 * np.sum(np.where(p > 0, p * (logp_p - lmix), 0.0), axis=-1) + \
         0.5 * np.sum(np.where(q > 0, q * (logp_m - lmix), 0.0), axis=-1)
    ie = np.asarray(ep_inertial, dtype=np.float64)
    step = np.zeros((E, K), dtype=np.float64)
    for d in range(1, K):
        step[:, d] = np.linalg.norm(ie[:, d, :] - ie[:, d - 1, :], axis=1)
    cum = np.cumsum(step, axis=1)
    cum[:, 0] = 0.0
    emb = np.asarray(emb_ep, dtype=np.float64)
    es = emb[:, 0:1, :]
    dot = np.sum(emb * es, axis=-1)
    ne = np.linalg.norm(emb, axis=-1); ns = np.linalg.norm(es, axis=-1)
    ec = np.where(ne * ns > 0, dot / np.where(ne * ns > 0, ne * ns, 1.0), 0.0)
    el = np.linalg.norm(emb - es, axis=-1)
    hpf = np.asarray(hp, dtype=np.float64); hmf = np.asarray(hm, dtype=np.float64)
    dh = np.sum(hpf * hmf, axis=-1)
    nhp = np.linalg.norm(hpf, axis=-1); nhm = np.linalg.norm(hmf, axis=-1)
    hc = np.where(nhp * nhm > 0, dh / np.where(nhp * nhm > 0, nhp * nhm, 1.0), 0.0)
    hl = np.linalg.norm(hpf - hmf, axis=-1)
    B = np.stack([age_all, hp_ent, hm_ent, maxp, maxq, js], axis=-1)
    C = np.stack([age_all, hp_ent, hm_ent, maxp, maxq, js, ec, el, cum, hc, hl], axis=-1)
    A = age_all[..., None]
    fv = valid.reshape(-1); idx = np.flatnonzero(fv)
    ep_ids = np.repeat(np.arange(E, dtype=np.int64), K)
    return {
        "delta_ep": delta,
        "ce_plus_ep": np.where(valid, cep, np.nan),
        "ce_minus_ep": np.where(valid, cem, np.nan),
        "features_A": A.reshape(-1, 1)[idx].astype(np.float64),
        "features_B": B.reshape(-1, 6)[idx].astype(np.float64),
        "features_C": C.reshape(-1, 11)[idx].astype(np.float64),
        "feature_delta": delta.reshape(-1)[idx].astype(np.float64),
        "feature_labels": ep_labels.reshape(-1)[idx].astype(np.int64),
        "feature_d": d_grid.reshape(-1)[idx].astype(np.int64),
        "feature_episode": ep_ids[idx],
    }


def indep_replay_participant(model, ann: IndepAnnotation, rotation: int, participant: str,
                             K: int, offset: int, device,
                             inertial_override=None, visual_override=None) -> dict:
    inertial_full = indep_load_standardized(rotation, participant, "inertial")
    visual_full = indep_load_standardized(rotation, participant, "visual")
    if inertial_override is not None:
        inertial_full = inertial_override
    if visual_override is not None:
        visual_full = visual_override
    T = int(inertial_full.shape[0])
    T_keep = (T // int(K)) * int(K)
    inertial = np.asarray(inertial_full[:T_keep], dtype=np.float32)
    visual = np.asarray(visual_full[:T_keep], dtype=np.float32)
    labels = ann.labels(participant, T)[:T_keep].astype(np.int64)
    sch = indep_schedule(T_keep, int(K), int(offset))
    periodic_logits, periodic_hseq = indep_periodic_rollout(
        model, inertial, visual, sch["starts"], sch["age_after"], device, chunk_rows=128)
    starts = sch["starts"]; E = int(starts.shape[0]); K = int(K)
    valid = sch["valid"]; row_grid = sch["row_grid"]; lengths = sch["lengths"]
    h_before = np.zeros((E, 128), dtype=np.float32)
    nz = starts > 0
    h_before[nz] = periodic_hseq[starts[nz] - 1]
    safe_grid = np.minimum(row_grid, T_keep - 1)
    ep_inertial = np.ascontiguousarray(inertial[safe_grid], dtype=np.float32)
    ep_inertial = np.where(valid[..., None], ep_inertial, np.float32(0.0)).astype(np.float32, copy=False)
    ep_labels = np.where(valid, labels[safe_grid], -1).astype(np.int64)
    # P+ branch outputs are actual periodic trajectory outputs at episode rows.
    lp = np.ascontiguousarray(periodic_logits[safe_grid], dtype=np.float32)
    lp = np.where(valid[..., None], lp, np.float32(0.0)).astype(np.float32, copy=False)
    hp = np.ascontiguousarray(periodic_hseq[safe_grid], dtype=np.float32)
    hp = np.where(valid[..., None], hp, np.float32(0.0)).astype(np.float32, copy=False)
    with torch.no_grad():
        x = torch.as_tensor(ep_inertial.transpose(1, 0, 2), dtype=torch.float32, device=device)
        emb_t = model.inertial_proj(x)
        h0 = torch.as_tensor(h_before, dtype=torch.float32, device=device).view(1, E, 128).contiguous()
        age_minus = np.minimum(10, sch["pre_age"][:, None].astype(np.int64) +
                               np.arange(K, dtype=np.int64)[None, :])
        age_t = torch.as_tensor(age_minus.T, dtype=torch.float32, device=device).contiguous()
        vis_zero = torch.zeros((K, E, 128), dtype=torch.float32, device=device)
        mask_zero = torch.zeros((K, E), dtype=torch.bool, device=device)
        lm_t, _hn, hm_t = indep_forward_post_emb(model, emb_t, vis_zero, mask_zero, age_t, h0)
        lm = lm_t.permute(1, 0, 2).detach().cpu().numpy().astype(np.float32)
        hm = hm_t.permute(1, 0, 2).detach().cpu().numpy().astype(np.float32)
        emb_ep = emb_t.permute(1, 0, 2).detach().cpu().numpy().astype(np.float32)
    feats = indep_ts_features(ep_inertial, ep_labels, valid, lp, lm, hp, hm, emb_ep, sch["pre_age"])
    out = {
        "participant": participant, "T": T, "T_keep": T_keep, "K": K, "offset": int(offset),
        "starts": starts, "lengths": lengths, "pre_age": sch["pre_age"],
        "valid": valid, "labels_ep": ep_labels, "labels_keep": labels,
        "periodic_logits": periodic_logits, "p_plus_logits": lp, "p_minus_logits": lm,
        "p_plus_hidden": hp, "p_minus_hidden": hm, "emb_i_ep": emb_ep,
        "ep_inertial": ep_inertial,
    }
    out.update(feats)
    return out


# ---------------------------------------------------------------------------
# Independent policy models / actions
# ---------------------------------------------------------------------------

class IndepMLP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(int(d), 64), nn.ReLU(),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def indep_ridge_fit(X_raw, y, alpha=1.0, stdzr=None):
    X = np.asarray(X_raw, dtype=np.float64)
    if stdzr is None:
        mean = np.mean(X, axis=0)
        var = np.maximum(np.mean(X * X, axis=0) - mean * mean, 0.0)
        std = np.sqrt(var)
        std = np.where(std == 0.0, 1.0, std)
        stdzr = {"mean": mean, "std": std}
    Xs = (X - stdzr["mean"][None, :]) / stdzr["std"][None, :]
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    mx = np.mean(Xs, axis=0)
    Xc = Xs - mx
    ybar = float(np.mean(yv))
    d = Xs.shape[1]
    A = Xc.T @ Xc + float(alpha) * np.eye(d)
    b = Xc.T @ (yv - ybar)
    coef = np.linalg.solve(A, b)
    intercept = ybar - float(mx @ coef)
    return stdzr, coef, intercept


def indep_ridge_predict(model, X):
    X = np.asarray(X, dtype=np.float64)
    Xs = (X - np.asarray(model["mean"], dtype=np.float64)[None, :]) / np.asarray(model["std"], dtype=np.float64)[None, :]
    return (Xs @ np.asarray(model["coef"], dtype=np.float64) + float(model["intercept"])).astype(np.float64)


def indep_mlp_predict(model, X, device):
    Xs = ((np.asarray(X, dtype=np.float64) - np.asarray(model["mean"], dtype=np.float64)[None, :]) /
          np.asarray(model["std"], dtype=np.float64)[None, :]).astype(np.float32)
    net = IndepMLP(int(model["input_dim"])).to(device)
    net.load_state_dict({k: v.to(device) for k, v in model["state_dict"].items()})
    net.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, Xs.shape[0], 16384):
            xb = torch.as_tensor(Xs[s:s + 16384], dtype=torch.float32, device=device)
            outs.append(net(xb).detach().cpu().numpy().astype(np.float64))
    return np.concatenate(outs, axis=0) if outs else np.zeros((0,), dtype=np.float64)


def indep_actions_from_pred(d_flat: np.ndarray, pred_flat: np.ndarray) -> np.ndarray:
    d = np.asarray(d_flat, dtype=np.int64)
    p = np.asarray(pred_flat, dtype=np.float64)
    out = np.zeros(d.shape[0], dtype=np.int8)
    sub = d > 0
    out[sub] = np.where(p[sub] >= 0.0, 0, 1).astype(np.int8)
    return out


def indep_rule_actions(arm: str, d_flat, delta_flat=None, B_flat=None, tau=None) -> np.ndarray:
    d = np.asarray(d_flat, dtype=np.int64)
    if arm == "always_plus":
        return np.zeros(d.shape[0], dtype=np.int8)
    if arm == "always_minus_after_acquisition":
        return (d > 0).astype(np.int8)
    if arm == "fixed_expiration":
        return (d >= int(tau)).astype(np.int8)
    if arm == "lower_entropy":
        hp = np.asarray(B_flat[:, 1], dtype=np.float64)
        hm = np.asarray(B_flat[:, 2], dtype=np.float64)
        return ((d > 0) & (hm < hp)).astype(np.int8)
    if arm == "pointwise_ce_oracle":
        delta = np.asarray(delta_flat, dtype=np.float64)
        return ((d > 0) & (delta < 0.0)).astype(np.int8)
    raise ValueError(arm)


def indep_run_actions(run_id: str, rec: dict, models_bundle: dict, X_feats: Dict[str, np.ndarray],
                      d_flat: np.ndarray, delta_flat: np.ndarray, device) -> np.ndarray:
    arm = rec["arm"]
    if arm in ("always_plus", "always_minus_after_acquisition", "fixed_expiration",
               "lower_entropy", "pointwise_ce_oracle"):
        tau = models_bundle.get("fixed_expiration_threshold")
        return indep_rule_actions(arm, d_flat, delta_flat=delta_flat,
                                  B_flat=X_feats["B"], tau=tau)
    model = models_bundle["models"][run_id]
    feat = rec["feature"]
    pred = indep_ridge_predict(model, X_feats[feat]) if model["type"] == "ridge" else \
           indep_mlp_predict(model, X_feats[feat], device)
    return indep_actions_from_pred(d_flat, pred)


# ---------------------------------------------------------------------------
# Independent metrics/statistics
# ---------------------------------------------------------------------------

def indep_evaluate_logits(logits: np.ndarray, labels: np.ndarray) -> dict:
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if x.ndim != 2 or x.shape[1] != 19 or x.shape[0] != y.shape[0] or y.size == 0:
        raise ValueError("invalid metric inputs")
    logp = indep_log_softmax64(x)
    ce = float(-np.mean(logp[np.arange(y.shape[0]), y], dtype=np.float64))
    pred = np.argmax(x, axis=1)
    acc = float(np.mean(pred == y))
    cm = np.zeros((19, 19), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    f1s = []
    for c in range(19):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - cm[c, c])
        fn = float(cm[c, :].sum() - cm[c, c])
        den = 2.0 * tp + fp + fn
        f1s.append(2.0 * tp / den if den > 0 else 0.0)
    macro19 = float(np.mean(f1s))
    f1s18 = []
    for c in range(1, 19):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - cm[c, c])
        fn = float(cm[c, :].sum() - cm[c, c])
        den = 2.0 * tp + fp + fn
        f1s18.append(2.0 * tp / den if den > 0 else 0.0)
    return {"ce": ce, "accuracy": acc, "macro_f1_19": macro19,
            "foreground_macro_f1_18": float(np.mean(f1s18)), "n_rows": int(y.size)}


def indep_selected_logits(periodic_logits, p_plus_logits, p_minus_logits, starts, K, valid, action_full):
    sel = np.asarray(periodic_logits, dtype=np.float32).copy()
    row_grid = np.asarray(starts, dtype=np.int64)[:, None] + np.arange(int(K), dtype=np.int64)[None, :]
    rows = row_grid[valid]
    acts = np.asarray(action_full, dtype=np.int64)[rows]
    if not np.all((acts == 0) | (acts == 1)):
        raise ValueError("episode action values must be 0/1")
    branch = np.where((acts == 0)[:, None], np.asarray(p_plus_logits)[valid],
                      np.asarray(p_minus_logits)[valid])
    sel[rows] = branch.astype(np.float32)
    return sel


def indep_transition_masks(labels, K):
    y = np.asarray(labels, dtype=np.int64)
    B = y.shape[0] // int(K)
    lb = y.reshape(B, int(K))
    trans = np.any(lb[:, 1:] != lb[:, :-1], axis=1)
    return np.repeat(trans, int(K)), np.repeat(~trans, int(K))


def indep_full_metrics(selected, labels, K):
    met = indep_evaluate_logits(selected, labels)
    rt, rnt = indep_transition_masks(labels, K)
    out = {"ce": met["ce"], "accuracy": met["accuracy"], "macro_f1_19": met["macro_f1_19"],
           "foreground_macro_f1_18": met["foreground_macro_f1_18"]}
    if bool(rt.any()):
        mt = indep_evaluate_logits(selected[rt], np.asarray(labels)[rt])
        out["transition_f1"] = mt["macro_f1_19"]
    else:
        out["transition_f1"] = None
    if bool(rnt.any()):
        mn = indep_evaluate_logits(selected[rnt], np.asarray(labels)[rnt])
        out["nontransition_f1"] = mn["macro_f1_19"]
    else:
        out["nontransition_f1"] = None
    return out


def indep_switch_metrics(action_full, starts, K, valid):
    act = np.asarray(action_full, dtype=np.int64)
    row_grid = np.asarray(starts, dtype=np.int64)[:, None] + np.arange(int(K), dtype=np.int64)[None, :]
    a_ep = np.full((starts.shape[0], int(K)), 2, dtype=np.int64)
    a_ep[valid] = act[row_grid[valid]]
    sub = valid[:, 1:]
    diffs = (a_ep[:, 1:] != a_ep[:, :-1]) & sub
    total_sw = int(diffs.sum())
    total_sub = int(np.sum(sub))
    E = int(valid.shape[0])
    neg_rows = int(np.sum(valid & (a_ep == 1) & (np.broadcast_to(np.arange(int(K))[None, :], a_ep.shape) > 0)))
    return {"switch_rate_per_subsequent_row": float(total_sw / total_sub) if total_sub > 0 else 0.0,
            "total_switches": total_sw, "total_subsequent_rows": total_sub,
            "episode_switch_fraction": float(np.mean(np.any(diffs, axis=1))) if E > 0 else 0.0,
            "negative_branch_fraction": float(neg_rows / total_sub) if total_sub > 0 else 0.0}


def indep_auroc(scores, harmful):
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(harmful, dtype=bool).reshape(-1)
    npos = int(np.sum(y)); nneg = int(np.sum(~y))
    if npos == 0 or nneg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(ss.shape[0], dtype=np.float64)
    i = 0
    while i < ss.shape[0]:
        j = i + 1
        while j < ss.shape[0] and ss[j] == ss[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    r_orig = np.empty_like(ranks); r_orig[order] = ranks
    return float((float(r_orig[y].sum()) - npos * (npos + 1) / 2.0) / (float(npos) * float(nneg)))


def indep_bootstrap_indices(n=17, draws=10000, seed=42):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed)])))
    return rng.integers(0, int(n), size=(int(draws), int(n)))


def indep_bootstrap_ci(values, idx):
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5], method="linear")
    return float(lo), float(hi)


def indep_tol_close(a, b, atol=ATOL_F32, rtol=RTOL_F32):
    x = np.asarray(a, dtype=np.float64); y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        return {"shape_match": False, "max_abs": float("inf"), "violations": int(x.size + y.size)}
    d = np.abs(x - y)
    tol = atol + rtol * np.abs(y)
    return {"shape_match": True, "max_abs": float(d.max()) if d.size else 0.0,
            "violations": int(np.count_nonzero(d > tol))}


def indep_fixed_point_features(X_raw, mean, std):
    return ((np.asarray(X_raw, dtype=np.float64) - np.asarray(mean)[None, :]) /
            np.asarray(std)[None, :]).astype(np.float64)
