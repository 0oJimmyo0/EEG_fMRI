#!/usr/bin/env python3
"""PB-N6 shared core: candidate/prefix reconstruction, legal deployable features,
sparse visual execution and diagnostic/deployable path separation.

Frozen PB-N3B/N3C/N3D/N4/N5A/N5B modules are read-only dependencies.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PB = os.path.abspath(os.path.join(HERE, ".."))
for rel in ("../pbn3b", "../pbn3c", "../pbn3d", "../pbn4", "../pbn5d", "../pbn5b"):
    p = os.path.abspath(os.path.join(HERE, rel))
    if p not in sys.path:
        sys.path.insert(0, p)

from pbn3b_data import EXPECTED_T, WearDevRepository, rotations, sha256_file  # noqa: E402
from pbn3c_data import load_standardized, retained_len, make_periodic_mask  # noqa: E402
from pbn3c_metrics import evaluate_logits, log_softmax_np, cross_entropy_mean  # noqa: E402
from pbn3c_model import TemporalBackbone  # noqa: E402
from pbn3c_rollout import forward_sequence_no_delay, forward_sequence_with_visual_index_states  # noqa: E402
from pbn3d_baselines import ParticipantSlice, load_frozen_model  # noqa: E402
from pbn4_core import (  # noqa: E402
    PBN4_PRIV, build_reference_history, candidate_losses_for_blocks, replay_selected_blocks,
    block_age_matrix, prev_age_after_block, block_ce_from_logits, compute_diff_norm,
    REF_PARAMS_PATH,
)

P6_PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn6"
P6A_DIR = HERE
P6B_DIR = os.path.abspath(os.path.join(HERE, "..", "pbn6b"))
P6C_DIR = os.path.abspath(os.path.join(HERE, "..", "pbn6c"))
P6D_DIR = os.path.abspath(os.path.join(HERE, "..", "pbn6d"))
P6E_DIR = os.path.abspath(os.path.join(HERE, "..", "pbn6e"))
PBN3C_PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3c"
PBN3D_PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3d"
GROUPS = {
    "G0": ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"],
    "G1": ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
    "G2": ["sbj_3", "sbj_7", "sbj_11", "sbj_15"],
    "G3": ["sbj_4", "sbj_8", "sbj_12", "sbj_16"],
}
SEEDS = [2027, 2028, 2029]
KS = [5, 10]


def load_reference_params_file() -> dict:
    return json.load(open(REF_PARAMS_PATH, "r", encoding="utf-8"))


def get_ref_params(rotation: int, seed: int, K: int) -> dict:
    d = load_reference_params_file()["entries"]
    return d[f"rotation{int(rotation)}_seed{int(seed)}_K{int(K)}"]


def pnum(participant: str) -> int:
    return int(participant.split("_")[1])


def model_device(model: torch.nn.Module) -> torch.device:
    for p in model.parameters():
        return p.device
    return torch.device("cpu")


def participant_arrays(rotation: int, participant: str, repo: WearDevRepository, K: int) -> dict:
    """Standardized arrays on complete K-row blocks from row zero."""
    T = EXPECTED_T[pnum(participant)]
    T_keep = retained_len(T, int(K))
    inertial = np.asarray(load_standardized(rotation, participant, "inertial")[:T_keep], dtype=np.float32)
    visual = np.asarray(load_standardized(rotation, participant, "visual")[:T_keep], dtype=np.float32)
    labels = np.asarray(repo.get_labels(participant)[:T_keep], dtype=np.int64)
    if inertial.shape != (T_keep, 600) or visual.shape != (T_keep, 2048) or labels.shape != (T_keep,):
        raise ValueError("participant array shape mismatch")
    prev = inertial[:-1]
    curr = inertial[1:]
    diffs = np.linalg.norm(curr.astype(np.float64) - prev.astype(np.float64), axis=1)
    diff_norm = np.concatenate([np.zeros(1, dtype=np.float64), diffs])
    return {
        "participant": participant, "T": int(T), "T_keep": int(T_keep), "K": int(K),
        "B": int(T_keep // int(K)), "inertial": inertial, "visual": visual,
        "labels": labels, "diff_norm": diff_norm.astype(np.float64),
    }


# ---------------------------------------------------------------------------
# Causal no-read prefix states (diagnostic batch form and deployable step form)
# ---------------------------------------------------------------------------

def prefix_hidden_all(model: torch.nn.Module, inertial_blocks: np.ndarray,
                      h_before: np.ndarray, prev_age_before: np.ndarray,
                      chunk_blocks: int = 256) -> np.ndarray:
    """Hidden state immediately before each local row t under no earlier read in block.

    Returns float32 [B,K,128].  h_prefix[t]=h_before for t=0, else hidden after rows 0..t-1
    processed with mask=0 and age min(prev_age_before+1+r,10).  Implemented as stepped
    no-read row updates (sequence length 1) to match the legal deployable row-step path.
    """
    dev = model_device(model)
    ib = np.asarray(inertial_blocks, dtype=np.float32)
    hb = np.asarray(h_before, dtype=np.float32)
    pb = np.asarray(prev_age_before, dtype=np.int64)
    if ib.ndim != 3 or ib.shape[2] != 600:
        raise ValueError("inertial_blocks must [B,K,600]")
    B, K, _ = ib.shape
    if hb.shape != (B, 128) or pb.shape != (B,):
        raise ValueError("h_before/prev_age_before shape mismatch")
    outs = []
    with torch.no_grad():
        for s in range(0, B, int(chunk_blocks)):
            e = min(B, s + int(chunk_blocks)); b = e - s
            h = torch.as_tensor(hb[s:e], dtype=torch.float32, device=dev).view(1, b, 128).contiguous()
            prefix = np.zeros((K, b, 128), dtype=np.float32)
            for t in range(K):
                prefix[t] = h[0].detach().cpu().numpy().astype(np.float32)
                if t < K - 1:
                    age_t = np.minimum(pb[s:e] + 1 + t, 10).astype(np.float32)
                    x = torch.as_tensor(np.asarray(ib[s:e, t, :], dtype=np.float32), dtype=torch.float32, device=dev).view(1, b, 600)
                    _, h, _ = forward_embeddings(
                        model, x,
                        torch.zeros((1, b, model.proj_dim), dtype=torch.float32, device=dev),
                        torch.zeros((1, b), dtype=torch.bool, device=dev),
                        torch.as_tensor(age_t, dtype=torch.float32, device=dev).view(1, b),
                        h,
                    )
            outs.append(prefix.transpose(1, 0, 2).astype(np.float32, copy=False))
    return np.concatenate(outs, axis=0)


def sequential_prefix_hidden(model: torch.nn.Module, inertial_block: np.ndarray,
                             h_before: np.ndarray, prev_age_before: int) -> np.ndarray:
    """Strict sequential no-read prefix hidden states [K,128] (legality reference)."""
    dev = model_device(model)
    ib = np.asarray(inertial_block, dtype=np.float32)
    K = ib.shape[0]
    h = torch.as_tensor(np.asarray(h_before, dtype=np.float32), dtype=torch.float32, device=dev).view(1, 1, 128).contiguous()
    out = np.zeros((K, 128), dtype=np.float32)
    with torch.no_grad():
        for t in range(K):
            out[t] = h[0, 0, :].detach().cpu().numpy().astype(np.float32)
            if t < K - 1:
                age_t = min(int(prev_age_before) + 1 + t, 10)
                logits, h, _ = forward_embeddings(
                    model,
                    torch.as_tensor(ib[t], dtype=torch.float32, device=dev).view(1, 1, 600),
                    torch.zeros((1, 1, 128), dtype=torch.float32, device=dev),
                    torch.zeros((1, 1), dtype=torch.bool, device=dev),
                    torch.tensor([[float(age_t)]], dtype=torch.float32, device=dev),
                    h,
                )
    return out


def hidden_after_no_read_prefix(model: torch.nn.Module, inertial_block: np.ndarray,
                                h_before: np.ndarray, prev_age_before: int,
                                n_rows: int) -> np.ndarray:
    """Hidden after consuming exactly n_rows no-read rows 0..n_rows-1 (strict sequential)."""
    dev = model_device(model)
    ib = np.asarray(inertial_block, dtype=np.float32)
    h = torch.as_tensor(np.asarray(h_before, dtype=np.float32), dtype=torch.float32, device=dev).view(1, 1, 128).contiguous()
    with torch.no_grad():
        for t in range(int(n_rows)):
            age_t = min(int(prev_age_before) + 1 + t, 10)
            _, h, _ = forward_embeddings(
                model,
                torch.as_tensor(ib[t], dtype=torch.float32, device=dev).view(1, 1, 600),
                torch.zeros((1, 1, 128), dtype=torch.float32, device=dev),
                torch.zeros((1, 1), dtype=torch.bool, device=dev),
                torch.tensor([[float(age_t)]], dtype=torch.float32, device=dev),
                h,
            )
    return h[0, 0, :].detach().cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# Block forward helpers matching TemporalBackbone.forward exactly
# ---------------------------------------------------------------------------

def forward_embeddings(model: torch.nn.Module, inertial: torch.Tensor, vis_emb: torch.Tensor,
                       mask_bool: torch.Tensor, age: torch.Tensor,
                       hidden: Optional[torch.Tensor] = None,
                       return_hidden_seq: bool = False):
    """Exact PB-N5B forward_from_embeddings equivalent of TemporalBackbone.forward."""
    emb_i = model.inertial_proj(inertial)
    mask_f = mask_bool.to(inertial.dtype).unsqueeze(-1)
    age_f = (age.to(inertial.dtype) / 10.0).unsqueeze(-1)
    gru_in = torch.cat([emb_i, vis_emb, mask_f, age_f], dim=-1)
    out, h_n = model.gru(gru_in, hidden)
    logits = model.classifier(out)
    if return_hidden_seq:
        return logits, h_n, out
    return logits, h_n, out


class SparseVisualStore:
    """Authorization-gated visual payload store; only fetch() indices are read/projected."""

    def __init__(self, visual_np: np.ndarray, device: torch.device):
        # Underlying private array is held by store only; record fetches and bytes.
        self.visual_np = np.asarray(visual_np)
        self.device = device
        self.fetch_indices: List[int] = []
        self.bytes_fetched = 0
        self.fetch_calls = 0
        self.proj_rows = 0
        self.proj_calls = 0
        self.unauthorized_touch_count = 0

    def fetch(self, indices: Sequence[int]) -> torch.Tensor:
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        if idx.size == 0:
            return torch.zeros((0, self.visual_np.shape[1]), dtype=torch.float32, device=self.device)
        if np.any(idx < 0) or np.any(idx >= self.visual_np.shape[0]):
            raise ValueError("visual fetch index out of range")
        arr = np.array(self.visual_np[idx], dtype=np.float32, copy=True)
        self.fetch_indices.extend([int(x) for x in idx.tolist()])
        self.bytes_fetched += int(arr.size * 4)
        self.fetch_calls += 1
        return torch.as_tensor(arr, dtype=torch.float32, device=self.device)


def sparse_project_visual(model: torch.nn.Module, store: SparseVisualStore,
                          indices: Sequence[int]) -> torch.Tensor:
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    if idx.size == 0:
        return torch.zeros((0, model.proj_dim), dtype=torch.float32, device=store.device)
    vrows = store.fetch(idx)
    emb = model.visual_proj(vrows)
    store.proj_rows += int(vrows.shape[0])
    store.proj_calls += 1
    return emb


def sparse_block_forward(model: torch.nn.Module, store: SparseVisualStore,
                         inertial_block: np.ndarray, hidden_in: torch.Tensor,
                         prev_age: int, action: int, abs_rows: Sequence[int]):
    """Execute one committed block with exactly one authorized sparse visual read."""
    dev = model_device(model)
    ib = np.asarray(inertial_block, dtype=np.float32)
    K = ib.shape[0]
    action = int(action)
    if action < 0 or action >= K:
        raise ValueError("action out of range")
    age = block_age_matrix(K, np.array([int(prev_age)], dtype=np.int64), np.array([action], dtype=np.int64))
    mask_b = np.zeros((K, 1), dtype=bool); mask_b[action, 0] = True
    x = torch.as_tensor(ib, dtype=torch.float32, device=dev).view(K, 1, 600)
    vis_emb = torch.zeros((K, 1, model.proj_dim), dtype=torch.float32, device=dev)
    auth_abs = int(list(abs_rows)[action])
    emb_v = sparse_project_visual(model, store, [auth_abs])  # only chosen row fetched
    vis_emb[action, 0, :] = emb_v[0]
    with torch.no_grad():
        logits, hnew, _ = forward_embeddings(
            model, x, vis_emb,
            torch.as_tensor(mask_b, dtype=torch.bool, device=dev),
            torch.as_tensor(age, dtype=torch.float32, device=dev),
            hidden_in,
        )
    return logits[:, 0, :].detach().cpu().numpy().astype(np.float32), hnew, auth_abs


def sparse_forward_sequence_index(model: torch.nn.Module, inertial_np: np.ndarray,
                                  store: SparseVisualStore, row_idx: np.ndarray,
                                  device: torch.device, chunk_rows: int = 128) -> dict:
    """Sparse sequence forward for arbitrary row visual index (-1 no read), matching PB-N5B."""
    T = int(inertial_np.shape[0])
    idx = np.asarray(row_idx, dtype=np.int64)
    mask_seq = (idx >= 0).astype(np.int8)
    # age_inputs_from_mask convention
    t = np.arange(T, dtype=np.int64)
    last = np.maximum.accumulate(np.where(mask_seq == 1, t, -10**9))
    age = np.where(last >= 0, np.minimum(10, t - last), 10).astype(np.int64)
    age = np.where(mask_seq == 1, 0, age).astype(np.float32)
    hidden = None
    outs = []
    inertial_bytes = 0
    with torch.no_grad():
        for s in range(0, T, int(chunk_rows)):
            e = min(T, s + int(chunk_rows)); L = e - s
            ii = idx[s:e]; valid = ii >= 0
            mb = torch.as_tensor(valid, dtype=torch.bool, device=device).view(L, 1)
            x = torch.as_tensor(np.asarray(inertial_np[s:e], dtype=np.float32), dtype=torch.float32, device=device).view(L, 1, 600)
            inertial_bytes += int(L * 600 * 4)
            vis_emb = torch.zeros((L, 1, model.proj_dim), dtype=torch.float32, device=device)
            if bool(valid.any()):
                auth = [int(x) for x in ii[valid].tolist()]
                emb = sparse_project_visual(model, store, auth)
                vis_emb[torch.as_tensor(valid, device=device), 0, :] = emb
            logits, hidden, _ = forward_embeddings(
                model, x, vis_emb, mb,
                torch.as_tensor(age[s:e], dtype=torch.float32, device=device).view(L, 1),
                hidden,
            )
            outs.append(logits[:, 0, :].detach().cpu())
    return {
        "logits": torch.cat(outs, dim=0).numpy().astype(np.float32, copy=False),
        "hidden": hidden[0, 0, :].detach().cpu().numpy().astype(np.float32) if hidden is not None else None,
        "inertial_bytes": int(inertial_bytes),
    }


# ---------------------------------------------------------------------------
# Diagnostic candidate losses and utilities (separate diagnostic path)
# ---------------------------------------------------------------------------

def direct_candidate_losses(model: torch.nn.Module, inertial_blocks: np.ndarray,
                            visual_blocks: np.ndarray, h_before: np.ndarray,
                            prev_age_before: np.ndarray, labels_blocks: np.ndarray,
                            K: int, chunk_blocks: int = 64) -> np.ndarray:
    """Independent direct per-candidate forward/CE (for PB-N4 parity verification)."""
    dev = model_device(model)
    ib = np.asarray(inertial_blocks, dtype=np.float32)
    vb = np.asarray(visual_blocks, dtype=np.float32)
    hb = np.asarray(h_before, dtype=np.float32)
    pb = np.asarray(prev_age_before, dtype=np.int64)
    lb = np.asarray(labels_blocks, dtype=np.int64)
    B, K0 = ib.shape[:2]
    if K0 != int(K) or vb.shape[:2] != (B, int(K)) or hb.shape != (B, 128) or pb.shape != (B,) or lb.shape != (B, int(K)):
        raise ValueError("candidate block input shape mismatch")
    losses = np.zeros((B, int(K)), dtype=np.float64)
    with torch.no_grad():
        for s in range(0, B, int(chunk_blocks)):
            e = min(B, s + int(chunk_blocks)); b = e - s
            x = torch.as_tensor(ib[s:e], dtype=torch.float32, device=dev).permute(1, 0, 2).contiguous()
            v = torch.as_tensor(vb[s:e], dtype=torch.float32, device=dev).permute(1, 0, 2).contiguous()
            h0 = torch.as_tensor(hb[s:e], dtype=torch.float32, device=dev).view(1, b, 128).contiguous()
            for j in range(int(K)):
                mask = np.zeros((b, int(K)), dtype=np.float32); mask[:, j] = 1.0
                age = block_age_matrix(int(K), pb[s:e], np.full(b, j, dtype=np.int64))
                logits, _ = model(
                    x, v,
                    torch.as_tensor(mask.T, dtype=torch.float32, device=dev),
                    torch.as_tensor(age, dtype=torch.float32, device=dev),
                    h0,
                )
                lg = logits.permute(1, 0, 2).detach().cpu().numpy().astype(np.float32)
                losses[s:e, j] = block_ce_from_logits(lg, lb[s:e])
    return losses


def candidate_losses_and_utilities(model: torch.nn.Module, inertial_blocks: np.ndarray,
                                   visual_blocks: np.ndarray, h_before: np.ndarray,
                                   prev_age_before: np.ndarray, labels_blocks: np.ndarray,
                                   K: int, ref_offset: int) -> dict:
    L = candidate_losses_for_blocks(model, inertial_blocks, visual_blocks, h_before, prev_age_before, labels_blocks, int(K))
    if L.shape[1] != int(K):
        raise ValueError("loss shape mismatch")
    r = int(ref_offset)
    U = L[:, r:r + 1] - L
    return {"L": L, "U": U, "ref_offset": r}


# ---------------------------------------------------------------------------
# Diagnostic feature definitions E0-E5 (full materialization for tests/evidence)
# ---------------------------------------------------------------------------

def pair_timing_columns(K: int, a: int, b: int) -> np.ndarray:
    denom = float(int(K) - 1) if int(K) > 1 else 1.0
    return np.array([float(a) / denom, float(b) / denom, float(b - a) / denom], dtype=np.float64)


def current_evidence_block(prefix_h: np.ndarray, inertial_blocks: np.ndarray,
                           diff_norm_blocks: np.ndarray, prev_age_before: np.ndarray,
                           t: int) -> np.ndarray:
    B, K, _ = inertial_blocks.shape
    t = int(t)
    age_t = np.minimum(np.asarray(prev_age_before, dtype=np.int64) + 1 + t, 10).astype(np.float64)
    return np.concatenate([
        np.asarray(prefix_h[:, t, :], dtype=np.float64),
        np.asarray(inertial_blocks[:, t, :], dtype=np.float64),
        np.asarray(diff_norm_blocks[:, t:t + 1], dtype=np.float64),
        age_t[:, None],
    ], axis=1)


def block_start_core(h_before: np.ndarray, inertial_blocks: np.ndarray,
                     diff_norm_blocks: np.ndarray, prev_age_before: np.ndarray) -> np.ndarray:
    pre_age = np.minimum(np.asarray(prev_age_before, dtype=np.int64) + 1, 10).astype(np.float64)
    return np.concatenate([
        pre_age[:, None],
        np.asarray(h_before, dtype=np.float64),
        np.asarray(inertial_blocks[:, 0, :], dtype=np.float64),
        np.asarray(diff_norm_blocks[:, 0:1], dtype=np.float64),
    ], axis=1)


def build_diagnostic_evidence(evidence: str, prefix_h: np.ndarray,
                              inertial_blocks: np.ndarray, visual_blocks: np.ndarray,
                              diff_norm_blocks: np.ndarray, h_before: np.ndarray,
                              prev_age_before: np.ndarray, K: int, a: int, b: int,
                              include_pair_cols: bool = True) -> np.ndarray:
    """Materialize E0-E4 diagnostic design (unstandardized float64) per protocol.

    E5 exact D_ab requires target D and is handled in PB-N6B.
    """
    K = int(K); a = int(a); b = int(b)
    B = inertial_blocks.shape[0]
    start_age = np.minimum(np.asarray(prev_age_before, dtype=np.int64) + 1, 10).astype(np.float64)[:, None]
    pair_cols = np.broadcast_to(pair_timing_columns(K, a, b)[None, :], (B, 3)).copy() if include_pair_cols else np.empty((B, 0), dtype=np.float64)
    hb = np.asarray(h_before, dtype=np.float64)
    istart = np.asarray(inertial_blocks[:, 0, :], dtype=np.float64)
    dstart = np.asarray(diff_norm_blocks[:, 0:1], dtype=np.float64)
    if evidence == "E0":
        return np.concatenate([start_age, pair_cols], axis=1)
    if evidence == "E1":
        return np.concatenate([start_age, hb, istart, dstart, pair_cols], axis=1)
    if evidence == "E2":
        cur = current_evidence_block(prefix_h, inertial_blocks, diff_norm_blocks, prev_age_before, a)
        return np.concatenate([start_age, hb, istart, dstart, cur, pair_cols], axis=1)
    if evidence == "E2_delay":
        cur = current_evidence_block(prefix_h, inertial_blocks, diff_norm_blocks, prev_age_before, max(0, a - 1))
        return np.concatenate([start_age, hb, istart, dstart, cur, pair_cols], axis=1)
    if evidence in ("E3", "E4"):
        cur = current_evidence_block(prefix_h, inertial_blocks, diff_norm_blocks, prev_age_before, a)
        parts = [start_age, hb, istart, dstart, cur, pair_cols,
                 np.asarray(inertial_blocks, dtype=np.float64).reshape(B, -1)]
        if evidence == "E4":
            parts.append(np.asarray(visual_blocks, dtype=np.float64).reshape(B, -1))
        return np.concatenate(parts, axis=1)
    raise ValueError(f"unknown evidence class {evidence}")


def build_diagnostic_cores(evidence: str, prefix_h: np.ndarray,
                           inertial_blocks: np.ndarray, visual_blocks: np.ndarray,
                           diff_norm_blocks: np.ndarray, h_before: np.ndarray,
                           prev_age_before: np.ndarray, K: int, a: int) -> List[np.ndarray]:
    """Block decomposition cores whose concatenation equals E-class core before constant pair cols.

    Used for cached-Gram dual ridge; concatenation preserves exact feature ordering
    (pair columns are fit-only constant within a pair and standardize to zero).
    """
    K = int(K); a = int(a)
    B = inertial_blocks.shape[0]
    start_age = np.minimum(np.asarray(prev_age_before, dtype=np.int64) + 1, 10).astype(np.float64)[:, None]
    hb = np.asarray(h_before, dtype=np.float64)
    istart = np.asarray(inertial_blocks[:, 0, :], dtype=np.float64)
    dstart = np.asarray(diff_norm_blocks[:, 0:1], dtype=np.float64)
    if evidence == "E0":
        return [start_age]
    if evidence == "E1":
        return [start_age, hb, istart, dstart]
    if evidence == "E2":
        cur = current_evidence_block(prefix_h, inertial_blocks, diff_norm_blocks, prev_age_before, a)
        return [start_age, hb, istart, dstart, cur]
    if evidence == "E2_delay":
        cur = current_evidence_block(prefix_h, inertial_blocks, diff_norm_blocks, prev_age_before, max(0, a - 1))
        return [start_age, hb, istart, dstart, cur]
    if evidence == "E3":
        cur = current_evidence_block(prefix_h, inertial_blocks, diff_norm_blocks, prev_age_before, a)
        return [start_age, hb, istart, dstart, cur, np.asarray(inertial_blocks, dtype=np.float64).reshape(B, -1)]
    if evidence == "E4":
        cur = current_evidence_block(prefix_h, inertial_blocks, diff_norm_blocks, prev_age_before, a)
        return [start_age, hb, istart, dstart, cur,
                np.asarray(inertial_blocks, dtype=np.float64).reshape(B, -1),
                np.asarray(visual_blocks, dtype=np.float64).reshape(B, -1)]
    raise ValueError(f"unknown evidence class {evidence}")


# ---------------------------------------------------------------------------
# Legal deployable feature bundle and sequential block decision execution
# ---------------------------------------------------------------------------

@dataclass
class LegalDecisionFeatures:
    t: int
    pre_age_block: float
    h_before: np.ndarray            # [128] float32/64
    inertial_start: np.ndarray      # [600]
    diff_start: float
    h_prefix_t: np.ndarray          # [128]
    inertial_t: np.ndarray          # [600]
    diff_t: float
    age_t: float
    history_h_prefix: List[np.ndarray]
    history_inertial: List[np.ndarray]
    history_diff: List[float]
    history_age: List[float]
    K: int

    def e1_vector(self) -> np.ndarray:
        return np.concatenate([
            np.array([self.pre_age_block], dtype=np.float64),
            np.asarray(self.h_before, dtype=np.float64),
            np.asarray(self.inertial_start, dtype=np.float64),
            np.array([self.diff_start], dtype=np.float64),
        ])

    def e2_vector(self) -> np.ndarray:
        return np.concatenate([
            self.e1_vector(),
            np.asarray(self.h_prefix_t, dtype=np.float64),
            np.asarray(self.inertial_t, dtype=np.float64),
            np.array([self.diff_t, self.age_t], dtype=np.float64),
        ])

    def e2_delayed_vector(self) -> np.ndarray:
        t2 = max(0, int(self.t) - 1)
        return np.concatenate([
            self.e1_vector(),
            np.asarray(self.history_h_prefix[t2], dtype=np.float64),
            np.asarray(self.history_inertial[t2], dtype=np.float64),
            np.array([self.history_diff[t2], self.history_age[t2]], dtype=np.float64),
        ])

    def no_gru_vector(self) -> np.ndarray:
        return np.concatenate([
            np.array([self.pre_age_block], dtype=np.float64),
            np.asarray(self.inertial_start, dtype=np.float64),
            np.array([self.diff_start], dtype=np.float64),
            np.asarray(self.inertial_t, dtype=np.float64),
            np.array([self.diff_t, self.age_t], dtype=np.float64),
        ])

    def variant_vector(self, variant: str) -> np.ndarray:
        if variant == "e2":
            return self.e2_vector()
        if variant == "e1":
            return self.e1_vector()
        if variant == "e2_delayed":
            return self.e2_delayed_vector()
        if variant == "no_gru":
            return self.no_gru_vector()
        raise ValueError(f"unknown deployable feature variant {variant}")


def make_legal_features(t: int, K: int, pre_age_block: float,
                        h_before: np.ndarray, inertial_start: np.ndarray, diff_start: float,
                        h_prefix_t: np.ndarray, inertial_t: np.ndarray, diff_t: float, age_t: float,
                        history_h_prefix: List[np.ndarray], history_inertial: List[np.ndarray],
                        history_diff: List[float], history_age: List[float]) -> LegalDecisionFeatures:
    # copy legal arrays only; no diagnostic arrays exposed
    return LegalDecisionFeatures(
        t=int(t), pre_age_block=float(pre_age_block),
        h_before=np.array(h_before, dtype=np.float32, copy=True),
        inertial_start=np.array(inertial_start, dtype=np.float32, copy=True),
        diff_start=float(diff_start),
        h_prefix_t=np.array(h_prefix_t, dtype=np.float32, copy=True),
        inertial_t=np.array(inertial_t, dtype=np.float32, copy=True),
        diff_t=float(diff_t), age_t=float(age_t),
        history_h_prefix=[np.array(x, dtype=np.float32, copy=True) for x in history_h_prefix],
        history_inertial=[np.array(x, dtype=np.float32, copy=True) for x in history_inertial],
        history_diff=[float(x) for x in history_diff],
        history_age=[float(x) for x in history_age],
        K=int(K),
    )


class DeployableBlockDecider:
    """Produces strict legal no-read prefix features sequentially for one block.

    It never receives labels, candidate losses, diagnostic features, or full visual blocks.
    Visual payload is accessed only later through SparseVisualStore for the chosen action.
    """

    def __init__(self, model: torch.nn.Module, inertial_participant: np.ndarray,
                 diff_norm_participant: np.ndarray, device: torch.device):
        self.model = model
        self.inertial = np.asarray(inertial_participant, dtype=np.float32)
        self.diff = np.asarray(diff_norm_participant, dtype=np.float64)
        self.device = device

    def run_block_decisions(self, b: int, K: int, hidden_start: torch.Tensor,
                            prev_age: int, decide_fn) -> Tuple[int, Dict[str, Any]]:
        """Call decide_fn(features: LegalDecisionFeatures) -> (action_acquire_now: bool, info).

        decide_fn must return True to acquire at current t, else False to continue.
        At t=K-1 acquisition is forced regardless.
        """
        K = int(K); b = int(b); prev_age = int(prev_age)
        dev = self.device
        h_before_np = hidden_start[0, 0, :].detach().cpu().numpy().astype(np.float32)
        inertial_start = np.asarray(self.inertial[b], dtype=np.float32)
        diff_start = float(self.diff[b])
        pre_age_block = float(min(prev_age + 1, 10))
        h = hidden_start
        history_h_prefix: List[np.ndarray] = []
        history_inertial: List[np.ndarray] = []
        history_diff: List[float] = []
        history_age: List[float] = []
        prices: List[Dict[str, Any]] = []
        for t in range(K):
            h_pref = h[0, 0, :].detach().cpu().numpy().astype(np.float32)
            inertial_t = np.asarray(self.inertial[b + t], dtype=np.float32)
            diff_t = float(self.diff[b + t])
            age_t = float(min(prev_age + 1 + t, 10))
            history_h_prefix.append(h_pref)
            history_inertial.append(inertial_t)
            history_diff.append(diff_t)
            history_age.append(age_t)
            feats = make_legal_features(
                t, K, pre_age_block, h_before_np, inertial_start, diff_start,
                h_pref, inertial_t, diff_t, age_t,
                history_h_prefix, history_inertial, history_diff, history_age,
            )
            if t == K - 1:
                prices.append({"t": t, "forced_final": True})
                return t, {"decisions": prices, "history_h_prefix": list(history_h_prefix),
                           "history_inertial": list(history_inertial),
                           "history_diff": list(history_diff), "history_age": list(history_age)}
            acquire, info = decide_fn(feats)
            info = dict(info or {})
            info["t"] = t
            info["forced_final"] = False
            prices.append(info)
            if bool(acquire):
                return t, {"decisions": prices, "history_h_prefix": list(history_h_prefix),
                           "history_inertial": list(history_inertial),
                           "history_diff": list(history_diff), "history_age": list(history_age)}
            # Wait: commit row t as no-read, update recurrent state for next decision.
            with torch.no_grad():
                _, h, _ = forward_embeddings(
                    self.model,
                    torch.as_tensor(inertial_t, dtype=torch.float32, device=dev).view(1, 1, 600),
                    torch.zeros((1, 1, self.model.proj_dim), dtype=torch.float32, device=dev),
                    torch.zeros((1, 1), dtype=torch.bool, device=dev),
                    torch.tensor([[age_t]], dtype=torch.float32, device=dev),
                    h,
                )
        raise RuntimeError("unreachable")


# ---------------------------------------------------------------------------
# Sanity utilities
# ---------------------------------------------------------------------------

def max_abs_diff(a, b) -> float:
    x = np.asarray(a, dtype=np.float64); y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("shape mismatch")
    return float(np.max(np.abs(x - y))) if x.size else 0.0


def float_tolerance_ok(a, b, atol: float = 1e-6, rtol: float = 1e-5) -> Tuple[bool, float, int]:
    x = np.asarray(a, dtype=np.float64); y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        return False, float("inf"), int(max(x.size, y.size))
    d = np.abs(x - y)
    tol = atol + rtol * np.abs(y)
    return bool(np.all(d <= tol)), float(d.max()) if d.size else 0.0, int(np.count_nonzero(d > tol))


def exact_int_equal(a, b) -> bool:
    return bool(np.array_equal(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)))


def seed_torch_for_pbn6(seed_seq: Sequence[int]) -> int:
    return int(np.random.SeedSequence([int(v) for v in seed_seq]).generate_state(1)[0])


def save_json(path: str, obj: Any) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2); f.write("\n")
    os.replace(tmp, path)
    return sha256_file(path)


# ---------------------------------------------------------------------------
# Deterministic decision/tie rules (frozen protocol)
# ---------------------------------------------------------------------------

def pair_choose_a(pred_ab) -> np.ndarray:
    """PB-N6B pair rule: choose a iff predicted D_ab > 0, otherwise b."""
    p = np.asarray(pred_ab, dtype=np.float64)
    return p > 0.0


def acquire_if_positive(pred_adv) -> np.ndarray:
    """PB-N6C C2/C3 rule: acquire iff predicted advantage > 0; zero waits."""
    p = np.asarray(pred_adv, dtype=np.float64)
    return p > 0.0


def earliest_argmin(vals) -> int:
    """C1/oracle tie rule: earliest offset achieving the minimum."""
    v = np.asarray(vals, dtype=np.float64)
    if v.ndim != 1 or v.size == 0:
        raise ValueError("earliest_argmin requires nonempty 1-D values")
    return int(np.argmin(v))


def forced_final_acquire(t: int, K: int) -> bool:
    return int(t) == int(K) - 1
