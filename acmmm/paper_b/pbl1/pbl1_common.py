#!/usr/bin/env python3
"""PB-L1 shared production implementation: frozen protocol, schedule/episode
replay, matched P+/P- branches, Delta and nested features A/B/C.

Frozen read-only dependencies: PB-N3B data/labels, PB-N3C model/standardized
cache/rollout, PB-N3D optimized periodic reference offsets.  All new policy
fitting/scoring lives in pbl1_policy.py.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib
import json
import math
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PB_DIR = os.path.abspath(os.path.join(HERE, ".."))
for rel in ("pbn3b", "pbn3c", "pbn3d"):
    p = os.path.abspath(os.path.join(PB_DIR, rel))
    if p not in sys.path:
        sys.path.insert(0, p)

from pbn3b_data import EXPECTED_T, WearDevRepository, rotations, sha256_file  # noqa: E402
from pbn3c_data import (  # noqa: E402
    age_inputs_from_mask,
    load_standardized,
    make_periodic_mask,
    pre_acquisition_age_from_mask,
    retained_len,
)
from pbn3c_model import TemporalBackbone  # noqa: E402
from pbn3c_rollout import forward_sequence_with_visual_index_states  # noqa: E402
from pbn3d_baselines import load_frozen_model  # noqa: E402

PROTOCOL_PATH = os.path.join(HERE, "CMJ_PBL1_PROTOCOL_FROZEN.json")
PROTOCOL_SHA256 = "1d18eea1c7894af9e91994349147269b69055a116010211dc9dca104ac3eb901"
PRIVATE_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbl1"
REF_PARAMS_PATH = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3d/reference_policy_params.json"
REF_PARAMS_SHA256 = "4076393bd5662657a73aa1cf2944446a9f63bbfa82f78294e3f2df341013f7cd"
CKPT_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3c/models"
PBN3C_METRICS_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3c/metrics"
PBN3D_METRICS_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3d/metrics"

SEEDS = [2027, 2028, 2029]
FIT_SEEDS = [42, 1027, 3407, 67, 666]
KS = [10, 5]
NUM_CLASSES = 19
ATOL_F32 = 1e-6
RTOL_F32 = 1e-5
ATOL_F64 = 1e-10


def verify_protocol() -> str:
    if not os.path.isfile(PROTOCOL_PATH):
        raise FileNotFoundError("PB-L1 frozen protocol missing")
    got = sha256_file(PROTOCOL_PATH)
    if got != PROTOCOL_SHA256:
        raise RuntimeError(f"PB-L1 protocol hash mismatch: {got} != {PROTOCOL_SHA256}")
    return got


def load_reference_params() -> dict:
    if not os.path.isfile(REF_PARAMS_PATH):
        raise FileNotFoundError("frozen PB-N3D reference params missing")
    got = sha256_file(REF_PARAMS_PATH)
    if got != REF_PARAMS_SHA256:
        raise RuntimeError("frozen PB-N3D reference params hash mismatch")
    with open(REF_PARAMS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_ref_params(rotation: int, seed: int, K: int) -> dict:
    return load_reference_params()["entries"][f"rotation{int(rotation)}_seed{int(seed)}_K{int(K)}"]


def participant_num(participant: str) -> int:
    n = int(participant.split("_")[1])
    if n not in EXPECTED_T:
        raise ValueError("participant outside authorized development cohort")
    return n


def rotation_splits(rotation: int) -> dict:
    return rotations()[int(rotation)]


def load_frozen(rotation: int, seed: int, device):
    model, ckpt, ckpt_path = load_frozen_model(int(rotation), int(seed), device=device)
    return model, ckpt, ckpt_path


def make_schedule(T_keep: int, K: int, offset: int) -> dict:
    """Return periodic mask, acquisition starts, episode lengths, pre-age, row grid."""
    T_keep = int(T_keep)
    K = int(K)
    offset = int(offset)
    if T_keep <= 0 or T_keep % K != 0:
        raise ValueError("T_keep must be a positive multiple of K")
    if not (0 <= offset < K):
        raise ValueError("offset out of range")
    mask = make_periodic_mask(T_keep, K, offset)
    starts = np.flatnonzero(mask).astype(np.int64)
    B = T_keep // K
    if starts.shape != (B,):
        raise RuntimeError("periodic schedule start count mismatch")
    d_grid = np.arange(K, dtype=np.int64)[None, :]
    row_grid = starts[:, None] + d_grid
    valid = row_grid < T_keep
    lengths = valid.sum(axis=1).astype(np.int64)
    if np.any(lengths < 1):
        raise RuntimeError("empty acquisition episode")
    pre_age = pre_acquisition_age_from_mask(mask)[starts].astype(np.int64)
    age_after = age_inputs_from_mask(mask).astype(np.int64)
    return {
        "T_keep": T_keep,
        "K": K,
        "offset": offset,
        "mask": mask,
        "starts": starts,
        "B": int(B),
        "lengths": lengths,
        "pre_age": pre_age,
        "age_after": age_after,
        "row_grid": row_grid,
        "valid": valid,
        "episode_rows": int(valid.sum()),
    }


def load_participant_arrays(rotation: int, participant: str, repo: WearDevRepository, K: int) -> dict:
    n = participant_num(participant)
    T = int(EXPECTED_T[n])
    T_keep = int(retained_len(T, K))
    inertial = np.asarray(load_standardized(rotation, participant, "inertial")[:T_keep], dtype=np.float32)
    visual = np.asarray(load_standardized(rotation, participant, "visual")[:T_keep], dtype=np.float32)
    labels = np.asarray(repo.get_labels(participant)[:T_keep], dtype=np.int64)
    if inertial.shape != (T_keep, 600) or visual.shape != (T_keep, 2048) or labels.shape != (T_keep,):
        raise ValueError("participant array shape mismatch")
    return {"participant": participant, "pnum": n, "T": T, "T_keep": T_keep,
            "inertial": inertial, "visual": visual, "labels": labels}


def forward_from_embeddings(model: TemporalBackbone, emb_i: torch.Tensor,
                            vis_emb: torch.Tensor, mask_bool: torch.Tensor,
                            age: torch.Tensor, hidden: torch.Tensor | None = None):
    """Exact post-projection equivalent of frozen TemporalBackbone.forward.

    Official PyTorch GRU/Linear semantics verified against installed torch 2.12.1
    (https://pytorch.org/docs/stable/generated/torch.nn.GRU.html).
    """
    mask_f = mask_bool.to(emb_i.dtype).unsqueeze(-1)
    age_f = (age.to(emb_i.dtype) / 10.0).unsqueeze(-1)
    gru_in = torch.cat([emb_i, vis_emb, mask_f, age_f], dim=-1)
    out, h_n = model.gru(gru_in, hidden)
    logits = model.classifier(out)
    return logits, h_n, out


def log_softmax_np64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def row_ce_np64(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    logp = log_softmax_np64(logits)
    y = np.asarray(labels, dtype=np.int64)
    return -np.take_along_axis(logp, y[..., None], axis=-1)[..., 0]


def compute_features_episode(ep_inertial: np.ndarray, ep_labels: np.ndarray,
                             valid: np.ndarray, logits_plus: np.ndarray,
                             logits_minus: np.ndarray, hplus: np.ndarray,
                             hminus: np.ndarray, emb_i_ep: np.ndarray,
                             starts: np.ndarray, lengths: np.ndarray,
                             pre_age: np.ndarray) -> dict:
    """Compute row CE, Delta and nested A/B/C features from matched branches.

    ep_inertial: (E,K,600) standardized float32 (padded invalid rows zero)
    logits/hidden: (E,K,*); emb_i_ep: (E,K,128) frozen inertial projection.
    """
    E, K = valid.shape
    logp_p = log_softmax_np64(logits_plus)
    logp_m = log_softmax_np64(logits_minus)
    p = np.exp(logp_p)
    q = np.exp(logp_m)
    safe_labels = np.where(valid, ep_labels, 0).astype(np.int64)
    ce_p = -np.take_along_axis(logp_p, safe_labels[..., None], axis=-1)[..., 0]
    ce_m = -np.take_along_axis(logp_m, safe_labels[..., None], axis=-1)[..., 0]
    delta = ce_m - ce_p
    delta = np.where(valid, delta, np.nan).astype(np.float64)
    ce_p = np.where(valid, ce_p, np.nan)
    ce_m = np.where(valid, ce_m, np.nan)

    age_all = np.broadcast_to(np.arange(K, dtype=np.float64)[None, :], (E, K)).copy()
    age_minus_all = np.minimum(10, pre_age[:, None] + np.arange(K, dtype=np.int64)[None, :]).astype(np.float64)
    age_plus_all = age_all.copy()

    hp_ent = -np.sum(np.where(p > 0.0, p * logp_p, 0.0), axis=-1)
    hm_ent = -np.sum(np.where(q > 0.0, q * logp_m, 0.0), axis=-1)
    maxp = np.max(p, axis=-1)
    maxq = np.max(q, axis=-1)
    mix = 0.5 * (p + q)
    log_mix = np.log(mix, out=np.full_like(mix, -np.inf), where=mix > 0.0)
    kl_p = np.sum(np.where(p > 0.0, p * (logp_p - log_mix), 0.0), axis=-1)
    kl_q = np.sum(np.where(q > 0.0, q * (logp_m - log_mix), 0.0), axis=-1)
    js = 0.5 * kl_p + 0.5 * kl_q

    # Cumulative standardized-inertial path length from episode start.
    ie = ep_inertial.astype(np.float64)
    step = np.zeros((E, K), dtype=np.float64)
    for d in range(1, K):
        step[:, d] = np.linalg.norm(ie[:, d, :] - ie[:, d - 1, :], axis=1)
    cum_path = np.cumsum(step, axis=1)
    cum_path[:, 0] = 0.0

    # Frozen backbone inertial embeddings: current vs acquisition-time row.
    emb = emb_i_ep.astype(np.float64)
    emb_s = emb[:, 0:1, :]
    dot_e = np.sum(emb * emb_s, axis=-1)
    n_e = np.linalg.norm(emb, axis=-1)
    n_s = np.linalg.norm(emb_s, axis=-1)
    denom_e = n_e * n_s
    emb_cos = np.where(denom_e > 0.0, dot_e / np.where(denom_e > 0.0, denom_e, 1.0), 0.0)
    emb_l2 = np.linalg.norm(emb - emb_s, axis=-1)

    # Post-row branch hidden-state cosine / L2.
    hp = hplus.astype(np.float64)
    hm = hminus.astype(np.float64)
    dot_h = np.sum(hp * hm, axis=-1)
    n_hp = np.linalg.norm(hp, axis=-1)
    n_hm = np.linalg.norm(hm, axis=-1)
    denom_h = n_hp * n_hm
    h_cos = np.where(denom_h > 0.0, dot_h / np.where(denom_h > 0.0, denom_h, 1.0), 0.0)
    h_l2 = np.linalg.norm(hp - hm, axis=-1)

    B_all = np.stack([age_all, hp_ent, hm_ent, maxp, maxq, js], axis=-1)
    C_all = np.stack([age_all, hp_ent, hm_ent, maxp, maxq, js,
                      emb_cos, emb_l2, cum_path, h_cos, h_l2], axis=-1)
    A_all = age_all[..., None]

    flat_valid = valid.reshape(-1)
    flat_idx = np.flatnonzero(flat_valid)
    delta_rows = delta.reshape(-1)[flat_idx].astype(np.float64)
    labels_rows = ep_labels.reshape(-1)[flat_idx].astype(np.int64)
    d_rows = np.tile(np.arange(K, dtype=np.int64), E)[flat_idx]
    ep_rows = np.repeat(np.arange(E, dtype=np.int64), K)[flat_idx]
    A_rows = A_all.reshape(-1, 1)[flat_idx].astype(np.float64)
    B_rows = B_all.reshape(-1, 6)[flat_idx].astype(np.float64)
    C_rows = C_all.reshape(-1, 11)[flat_idx].astype(np.float64)
    return {
        "delta_ep": delta,
        "ce_plus_ep": np.where(valid, ce_p, np.nan),
        "ce_minus_ep": np.where(valid, ce_m, np.nan),
        "age_plus_ep": age_plus_all,
        "age_minus_ep": age_minus_all,
        "features_A": A_rows,
        "features_B": B_rows,
        "features_C": C_rows,
        "feature_delta": delta_rows,
        "feature_labels": labels_rows,
        "feature_d": d_rows,
        "feature_episode": ep_rows,
        "valid_mask": valid.astype(bool),
    }


def replay_participant(model: TemporalBackbone, rotation: int, participant: str,
                       repo: WearDevRepository, K: int, offset: int, device,
                       compute_features: bool = True) -> dict:
    """Reconstruct periodic trajectory and matched P+/P- episodes for one participant."""
    schedule = make_schedule(retained_len(EXPECTED_T[participant_num(participant)], K), K, offset)
    arrays = load_participant_arrays(rotation, participant, repo, K)
    T_keep = arrays["T_keep"]
    if T_keep != schedule["T_keep"]:
        raise RuntimeError("schedule/array length mismatch")
    inertial = arrays["inertial"]
    labels = arrays["labels"]
    starts = schedule["starts"]
    E = schedule["B"]
    K = int(K)
    lengths = schedule["lengths"]
    pre_age = schedule["pre_age"]
    row_grid = schedule["row_grid"]
    valid = schedule["valid"]

    # Authorized compact visual rows: only periodic scheduled acquisition rows are fetched.
    v_reads_np = np.ascontiguousarray(arrays["visual"][starts], dtype=np.float32)
    idx_compact = np.full(T_keep, -1, dtype=np.int64)
    idx_compact[starts] = np.arange(E, dtype=np.int64)
    t_periodic0 = time.perf_counter()
    periodic_logits, periodic_hseq, _ = forward_sequence_with_visual_index_states(
        model, inertial, v_reads_np, idx_compact, chunk_rows=128)
    periodic_seconds = time.perf_counter() - t_periodic0
    if periodic_logits.shape != (T_keep, NUM_CLASSES) or periodic_hseq.shape != (T_keep, 128):
        raise RuntimeError("periodic replay shape mismatch")

    h_before = np.zeros((E, 128), dtype=np.float32)
    nz = starts > 0
    h_before[nz] = periodic_hseq[starts[nz] - 1]
    if E > 0 and starts[0] == 0 and not np.allclose(h_before[0], 0.0):
        raise RuntimeError("first pre-read hidden must be zero when start==0")

    # Build padded episode inertial blocks without reading future rows.
    safe_grid = np.minimum(row_grid, T_keep - 1)
    ep_inertial = np.ascontiguousarray(inertial[safe_grid], dtype=np.float32)
    ep_inertial = np.where(valid[..., None], ep_inertial, np.float32(0.0)).astype(np.float32, copy=False)
    ep_labels = np.where(valid, labels[safe_grid], -1).astype(np.int64)

    dev = device
    t_branch0 = time.perf_counter()
    # P+ is the actual periodic trajectory continued from each cloned pre-read state
    # (acquire visual at s, then inertial-only until next scheduled read): its
    # predictions and post-row hidden states are the dense periodic rollout outputs.
    logits_plus = np.ascontiguousarray(periodic_logits[safe_grid], dtype=np.float32)
    logits_plus = np.where(valid[..., None], logits_plus, np.float32(0.0)).astype(np.float32, copy=False)
    hseq_periodic_grid = np.ascontiguousarray(periodic_hseq[safe_grid], dtype=np.float32)
    hplus = np.where(valid[..., None], hseq_periodic_grid, np.float32(0.0)).astype(np.float32, copy=False)
    emb_i_ep = None
    with torch.no_grad():
        x = torch.as_tensor(ep_inertial.transpose(1, 0, 2), dtype=torch.float32, device=dev)  # (K,E,600)
        emb_i_t = model.inertial_proj(x)  # (K,E,128)
        h0 = torch.as_tensor(h_before, dtype=torch.float32, device=dev).view(1, E, 128).contiguous()
        age_minus_np = np.minimum(10, pre_age[:, None].astype(np.int64) + np.arange(K, dtype=np.int64)[None, :])
        age_minus_t = torch.as_tensor(age_minus_np.T, dtype=torch.float32, device=dev).contiguous()
        vis_minus = torch.zeros((K, E, model.proj_dim), dtype=torch.float32, device=dev)
        mask_minus = torch.zeros((K, E), dtype=torch.bool, device=dev)
        logits_minus_t, _hnm, hseq_minus_t = forward_from_embeddings(
            model, emb_i_t, vis_minus, mask_minus, age_minus_t, h0)
        del vis_minus
        logits_minus = logits_minus_t.permute(1, 0, 2).detach().cpu().numpy().astype(np.float32)
        hminus = hseq_minus_t.permute(1, 0, 2).detach().cpu().numpy().astype(np.float32)
        emb_i_ep = emb_i_t.permute(1, 0, 2).detach().cpu().numpy().astype(np.float32)
        del x, emb_i_t, h0, age_minus_t, logits_minus_t, hseq_minus_t
    branch_seconds = time.perf_counter() - t_branch0

    row_idx = row_grid[valid]
    parity_diff = np.abs(logits_plus[valid] - periodic_logits[row_idx]).astype(np.float64)
    parity_tol = ATOL_F32 + RTOL_F32 * np.abs(periodic_logits[row_idx].astype(np.float64))
    parity_viol = int(np.count_nonzero(parity_diff > parity_tol))
    parity_max_abs = float(parity_diff.max()) if parity_diff.size else 0.0
    parity_max_rel = float(np.max(parity_diff / np.maximum(np.abs(periodic_logits[row_idx]), 1e-12))) if parity_diff.size else 0.0

    out = {
        "participant": participant, "pnum": int(arrays["pnum"]), "rotation": int(rotation),
        "K": K, "ref_offset": int(offset), "T": int(arrays["T"]), "T_keep": int(T_keep),
        "starts": starts, "lengths": lengths, "pre_age": pre_age,
        "valid_mask": valid.astype(bool), "labels_ep": ep_labels,
        "labels_keep": labels,
        "periodic_logits": periodic_logits.astype(np.float32),
        "p_plus_logits": logits_plus,
        "p_minus_logits": logits_minus,
        "p_plus_hidden": hplus,
        "p_minus_hidden": hminus,
        "emb_i_ep": emb_i_ep,
        "ep_inertial": ep_inertial,
        "parity": {"max_abs": parity_max_abs, "max_rel": parity_max_rel,
                   "tolerance_violations": parity_viol,
                   "n_compared": int(parity_diff.shape[0])},
        "visual_accounting": {
            "periodic_scheduled_rows": int(E),
            "p_plus_visual_rows": int(E),
            "p_minus_visual_rows": 0,
            "p_plus_visual_column_selection_indices": starts.astype(np.int64).tolist(),
            "projected_visual_rows": int(E),
            "projected_visual_bytes_float32": int(E * 2048 * 4),
            "unacquired_visual_rows_projected": 0,
        },
        "timing": {"periodic_seconds": float(periodic_seconds),
                   "branch_seconds": float(branch_seconds),
                   "episode_rows": int(schedule["episode_rows"])},
    }
    if compute_features:
        feats = compute_features_episode(
            ep_inertial, ep_labels, valid, logits_plus, logits_minus,
            hplus, hminus, emb_i_ep, starts, lengths, pre_age)
        out.update(feats)
    return out


# ---------------------------------------------------------------------------
# Analytic FLOPs formulas (documented; mirrored by independent checker)
# ---------------------------------------------------------------------------

def feature_extraction_flops_per_row(n_input: int) -> int:
    """Operation-count proxy for constructing nested features at a row."""
    n_input = int(n_input)
    flops_A = 1  # elapsed age subtraction
    flops_B_add = 2 * (19 * 6) + 2 * (19 * 2) + 2 * 18 + (19 * 4)
    # C adds: inertial embedding cos/L2 (3 ops per dim), path norm (2 per dim),
    # hidden cos/L2 (3 ops per dim).
    flops_C_add = 3 * 128 + 3 * 128 + 2 * 600
    if n_input == 1:
        return int(flops_A)
    if n_input == 6:
        return int(flops_A + flops_B_add)
    if n_input == 11:
        return int(flops_A + flops_B_add + flops_C_add)
    raise ValueError("unknown feature input dim")


def controller_inference_flops_per_row(n_input: int, model_type: str) -> int:
    """Proxy FLOPs per row for standardization + controller inference/decision."""
    d = int(n_input)
    std_flops = 2 * d
    if model_type == "ridge":
        return int(std_flops + 2 * d + 1 + 1)
    if model_type == "mlp":
        lin = 2 * d * 64 + 64 + 64 + 2 * 64 * 32 + 32 + 32 + 2 * 32 * 1 + 1
        return int(std_flops + lin + 1)
    if model_type == "rule":
        return 1
    if model_type == "oracle":
        return 1
    raise ValueError("unknown model_type")


def diagnostic_branch_flops_per_row(K: int) -> int:
    """Analytic multiply-add FLOPs for both diagnostic branches per episode row.

    One P+ and one P- branch process K rows each; P+ projects two visual rows? No:
    exactly one visual row (s) is projected, at d=0.  Per-row inertial projection,
    GRU input/hidden matmuls and classifier for both branches; average over K rows.
    """
    K = int(K)
    H = 128
    I = 2 * H + 2  # inertial emb 128 + visual emb 128 + mask + age
    inertial_linear = 2 * (600 * H)
    gru = 2 * (3 * H * I + 3 * H * H)
    classifier = 2 * (H * 19)
    per_branch_row = inertial_linear + gru + classifier
    visual_linear = 2 * (2048 * H)
    return int(2 * per_branch_row + visual_linear // K)
