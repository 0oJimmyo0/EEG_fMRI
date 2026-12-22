#!/usr/bin/env python3
"""PB-N3C/N3D/N4 torch rollout helpers with strict visual mask indexing."""
from __future__ import annotations

import numpy as np
import torch

from pbn3c_data import age_inputs_from_mask


def model_device(model):
    for p in model.parameters():
        return p.device
    return torch.device("cpu")


def forward_sequence_with_visual_index(model, inertial_std, visual_rows, visual_row_index, hidden0=None, chunk_rows: int = 128):
    """Run GRU over a participant with per-row visual payload index (-1=none).

    inertial_std: np float32 (T,600); visual_rows: np float32 (Tv,2048);
    visual_row_index: int array (T,) where >=0 means mask=1 at row t and payload
    visual_rows[index]. Masked rows never index/read visual_rows.
    Returns (logits np.float32 (T,19), final hidden tensor).
    """
    dev = model_device(model)
    T = int(inertial_std.shape[0])
    idx = np.asarray(visual_row_index, dtype=np.int64)
    if idx.shape != (T,):
        raise ValueError("visual_row_index length mismatch")
    if np.any(idx >= visual_rows.shape[0]) or np.any(idx < -1):
        raise ValueError("visual_row_index out of range")
    mask = (idx >= 0).astype(np.int8)
    age_full = age_inputs_from_mask(mask).astype(np.float32)
    in_all = torch.as_tensor(np.asarray(inertial_std, dtype=np.float32), device=dev)
    vis_all = torch.as_tensor(np.asarray(visual_rows, dtype=np.float32), device=dev)
    idx_t = torch.as_tensor(idx, device=dev)
    age_t_all = torch.as_tensor(age_full, device=dev)
    hidden = hidden0
    outs = []
    with torch.no_grad():
        for s in range(0, T, int(chunk_rows)):
            e = min(T, s + int(chunk_rows))
            L = e - s
            x = in_all[s:e].unsqueeze(1)  # (L,1,600)
            v = torch.zeros((L, 1, vis_all.shape[1]), dtype=torch.float32, device=dev)
            ii = idx_t[s:e]
            valid = ii >= 0
            if bool(valid.any()):
                v[valid, 0, :] = vis_all[ii[valid]]
            m = valid.unsqueeze(1).to(torch.float32)
            ag = age_t_all[s:e].unsqueeze(1)
            logits, hidden = model(x, v, m, ag, hidden)
            outs.append(logits[:, 0, :].detach().cpu())
    return torch.cat(outs, dim=0).numpy().astype(np.float32, copy=False), hidden


def forward_sequence_no_delay(model, inertial_std, visual_std, mask, hidden0=None, chunk_rows: int = 128):
    m = np.asarray(mask, dtype=np.int8)
    T = int(inertial_std.shape[0])
    if m.shape != (T,) or not np.all((m == 0) | (m == 1)):
        raise ValueError("invalid mask")
    idx = np.where(m == 1, np.arange(T, dtype=np.int64), -1)
    return forward_sequence_with_visual_index(model, inertial_std, visual_std, idx, hidden0=hidden0, chunk_rows=chunk_rows)


def step_model(model, inertial_row: np.ndarray, visual_row: np.ndarray | None, mask: int, age: int, hidden: torch.Tensor | None = None):
    """One-row forward for sequential heuristics/policies. visual_row None when mask=0."""
    dev = model_device(model)
    x = torch.as_tensor(np.asarray(inertial_row, dtype=np.float32), device=dev).view(1, 1, -1)
    if int(mask) == 1:
        if visual_row is None:
            raise ValueError("visual_row required when mask=1")
        v = torch.as_tensor(np.asarray(visual_row, dtype=np.float32), device=dev).view(1, 1, -1)
        m = torch.ones((1, 1), dtype=torch.float32, device=dev)
    else:
        v = torch.zeros((1, 1, model.visual_dim), dtype=torch.float32, device=dev)
        m = torch.zeros((1, 1), dtype=torch.float32, device=dev)
    ag = torch.tensor([[float(age)]], dtype=torch.float32, device=dev)
    with torch.no_grad():
        logits, new_hidden = model(x, v, m, ag, hidden)
    return logits[0, 0, :].detach().cpu().numpy().astype(np.float32, copy=False), new_hidden


def new_zero_hidden(model):
    dev = model_device(model)
    return torch.zeros((1, 1, model.hidden_dim), dtype=torch.float32, device=dev)


def forward_sequence_with_visual_index_states(model, inertial_std, visual_rows, visual_row_index, hidden0=None, chunk_rows: int = 128):
    """Like forward_sequence_with_visual_index but also returns GRU hidden state after every row."""
    dev = model_device(model)
    T = int(inertial_std.shape[0])
    idx = np.asarray(visual_row_index, dtype=np.int64)
    if idx.shape != (T,):
        raise ValueError("visual_row_index length mismatch")
    if np.any(idx >= visual_rows.shape[0]) or np.any(idx < -1):
        raise ValueError("visual_row_index out of range")
    mask = (idx >= 0).astype(np.int8)
    age_full = age_inputs_from_mask(mask).astype(np.float32)
    in_all = torch.as_tensor(np.asarray(inertial_std, dtype=np.float32), device=dev)
    vis_all = torch.as_tensor(np.asarray(visual_rows, dtype=np.float32), device=dev)
    idx_t = torch.as_tensor(idx, device=dev)
    age_t_all = torch.as_tensor(age_full, device=dev)
    hidden = hidden0
    outs = []
    houts = []
    with torch.no_grad():
        for s in range(0, T, int(chunk_rows)):
            e = min(T, s + int(chunk_rows))
            L = e - s
            x = in_all[s:e].unsqueeze(1)
            v = torch.zeros((L, 1, vis_all.shape[1]), dtype=torch.float32, device=dev)
            ii = idx_t[s:e]
            valid = ii >= 0
            if bool(valid.any()):
                v[valid, 0, :] = vis_all[ii[valid]]
            m = valid.unsqueeze(1).to(torch.float32)
            ag = age_t_all[s:e].unsqueeze(1)
            logits, hidden, hseq = model(x, v, m, ag, hidden, return_hidden_seq=True)
            outs.append(logits[:, 0, :].detach().cpu())
            houts.append(hseq[:, 0, :].detach().cpu())
    return (torch.cat(outs, dim=0).numpy().astype(np.float32, copy=False),
            torch.cat(houts, dim=0).numpy().astype(np.float32, copy=False), hidden)
