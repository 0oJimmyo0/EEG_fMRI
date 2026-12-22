#!/usr/bin/env python3
"""PB-N5 ablation controllers: delayed availability and history sensitivity."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for rel in ("../pbn3b", "../pbn3c", "../pbn3d", "../pbn4"):
    p = os.path.abspath(os.path.join(HERE, rel))
    if p not in sys.path:
        sys.path.insert(0, p)

from pbn3c_model import TemporalBackbone  # noqa: E402
from pbn3c_rollout import forward_sequence_with_visual_index, new_zero_hidden  # noqa: E402
from pbn3c_data import PBN3C_PRIV, load_standardized, make_periodic_mask, retained_len  # noqa: E402
from pbn3c_metrics import evaluate_logits  # noqa: E402
from pbn3d_baselines import ParticipantSlice, load_frozen_model  # noqa: E402
from pbn4_core import (  # noqa: E402
    PBN4_PRIV, PolicyRunner, block_age_matrix, block_ce_from_logits,
    build_reference_history, candidate_losses_for_blocks, replay_selected_blocks,
)
from pbn3b_data import EXPECTED_T, WearDevRepository, rotations  # noqa: E402

PBN5_PRIV = os.path.join(PBN3C_PRIV.replace("pbn3c", "pbn5"))


def candidate_losses_single_block(model, inertial_block, visual_block, h_before_vec, prev_age_before, labels_block, K):
    K = int(K)
    ib = np.broadcast_to(np.asarray(inertial_block, dtype=np.float32)[None, :, :], (K, K, 600))
    vb = np.broadcast_to(np.asarray(visual_block, dtype=np.float32)[None, :, :], (K, K, 2048))
    hb = np.broadcast_to(np.asarray(h_before_vec, dtype=np.float32)[None, :], (K, 128))
    pb = np.full(K, int(prev_age_before), dtype=np.int64)
    lb = np.broadcast_to(np.asarray(labels_block, dtype=np.int64)[None, :], (K, K))
    logits = replay_selected_blocks(model, ib, vb, hb, pb, lb, np.arange(K, dtype=np.int64))
    losses = block_ce_from_logits(logits, lb)
    # losses[b] is CE for candidate offset b.
    return np.asarray(losses, dtype=np.float64)


def delayed_periodic_schedule(T_keep, K, ref_offset, delay):
    """Current-row acquisition at b+ref_offset, delivery at acquisition+delay if in stream."""
    T_keep = int(T_keep); K = int(K); r = int(ref_offset); delay = int(delay)
    visual_idx = np.full(T_keep, -1, dtype=np.int64)
    acquisitions = 0; deliveries = 0; discarded = 0
    for b in range(0, T_keep - K + 1, K):
        acq_row = b + r
        acquisitions += 1
        delivery = acq_row + delay
        if delivery < T_keep:
            visual_idx[delivery] = acq_row
            deliveries += 1
        else:
            discarded += 1
    return visual_idx, acquisitions, deliveries, discarded


def run_delayed_periodic(model, rotation, participant, repo: WearDevRepository, K, ref_offset, delay):
    K = int(K); delay = int(delay); r = int(ref_offset)
    T = EXPECTED_T[int(participant.split("_")[1])]
    T_keep = retained_len(T, K)
    inertial = load_standardized(rotation, participant, "inertial")[:T_keep]
    visual = load_standardized(rotation, participant, "visual")[:T_keep]
    labels = repo.get_labels(participant)[:T_keep]
    visual_idx, acquisitions, deliveries, discarded = delayed_periodic_schedule(T_keep, K, r, delay)
    t0 = time.time()
    logits, _ = forward_sequence_with_visual_index(model, inertial, visual, visual_idx, chunk_rows=128)
    elapsed = time.time() - t0
    met = evaluate_logits(logits, labels)
    met.update({
        "visual_count": int(acquisitions),
        "deliveries": int(deliveries),
        "discarded_end_of_stream": int(discarded),
        "visual_reads_per_1000_rows": float(1000.0 * acquisitions / T_keep),
        "visual_acquisition_rate": float(acquisitions / T_keep),
        "controller_overhead": {"type": "delayed_periodic", "delay": delay, "decision_steps": int(T_keep // K),
                                "acquisition_events": int(acquisitions), "deliveries": int(deliveries),
                                "discarded_end_of_stream": int(discarded), "wall_seconds": elapsed},
        "evaluation_rows_per_second": float(T_keep / max(1e-9, elapsed)),
    })
    return met


def run_delayed_policy(model, policy_runner: PolicyRunner, rotation, participant, repo: WearDevRepository, K, ref_offset, delay, device):
    K = int(K); delay = int(delay); r = int(ref_offset)
    T = EXPECTED_T[int(participant.split("_")[1])]
    T_keep = retained_len(T, K)
    inertial = load_standardized(rotation, participant, "inertial")[:T_keep]
    visual = load_standardized(rotation, participant, "visual")[:T_keep]
    labels = repo.get_labels(participant)[:T_keep]
    ps = ParticipantSlice(rotation, participant, repo)
    diff_norm = ps.diff_norm[:T_keep]
    logits_out = np.zeros((T_keep, 19), dtype=np.float32)
    hidden = new_zero_hidden(model)
    prev_age = 10
    pending_delivery_payload = np.full(T_keep, -1, dtype=np.int64)
    acquisitions = 0; deliveries = 0; discarded = 0; probes = 0
    t0 = time.time()
    dev = device
    for bi in range(T_keep // K):
        b = bi * K
        pre_age = min(prev_age + 1, 10)
        h_vec = hidden[0, 0, :].detach().cpu().numpy().astype(np.float32)
        base = np.zeros((1, 730), dtype=np.float32)
        base[0, 0:128] = h_vec
        base[0, 128:728] = inertial[b]
        base[0, 728] = diff_norm[b]
        base[0, 729] = pre_age
        action_arr, _ = policy_runner.select(base, r)
        action = int(action_arr[0])
        probes += K
        acq_row = b + action
        acquisitions += 1
        delivery_row = acq_row + delay
        if delivery_row < T_keep:
            pending_delivery_payload[delivery_row] = acq_row
        else:
            discarded += 1
        idx_local = pending_delivery_payload[b:b + K].copy()
        deliveries += int((idx_local >= 0).sum())
        # Build K-row block inputs with incoming hidden state and exact local ages.
        x = torch.as_tensor(inertial[b:b + K][None, :, :], dtype=torch.float32, device=dev).permute(1, 0, 2).contiguous()
        v = torch.zeros((K, 1, 2048), dtype=torch.float32, device=dev)
        mask_local = idx_local >= 0
        if bool(mask_local.any()):
            vis_rows = torch.as_tensor(visual[idx_local[mask_local]], dtype=torch.float32, device=dev)
            v[mask_local, 0, :] = vis_rows
        age_local = np.zeros(K, dtype=np.float32)
        prev = prev_age
        for rr in range(K):
            pre = min(prev + 1, 10)
            if idx_local[rr] >= 0:
                age_local[rr] = 0.0
                prev = 0
            else:
                age_local[rr] = float(pre)
                prev = pre
        prev_age = prev
        m_t = torch.as_tensor(mask_local.astype(np.float32)[:, None], dtype=torch.float32, device=dev)
        age_t = torch.as_tensor(age_local[:, None], dtype=torch.float32, device=dev)
        with torch.no_grad():
            logits_b, hidden = model(x, v, m_t, age_t, hidden)
        logits_out[b:b + K] = logits_b[:, 0, :].detach().cpu().numpy().astype(np.float32, copy=False)
    elapsed = time.time() - t0
    met = evaluate_logits(logits_out, labels)
    met.update({
        "visual_count": int(acquisitions),
        "deliveries": int(deliveries),
        "discarded_end_of_stream": int(discarded),
        "visual_reads_per_1000_rows": float(1000.0 * acquisitions / T_keep),
        "visual_acquisition_rate": float(acquisitions / T_keep),
        "controller_overhead": {"type": "delayed_ridge", "delay": delay, "decision_steps": int(T_keep // K),
                                "acquisition_events": int(acquisitions), "deliveries": int(deliveries),
                                "discarded_end_of_stream": int(discarded), "candidate_forward_evals": int(probes),
                                "wall_seconds": elapsed},
        "evaluation_rows_per_second": float(T_keep / max(1e-9, elapsed)),
    })
    return met


def collect_deployed_policy_history_examples(model, runner: PolicyRunner, rotation, participant, repo: WearDevRepository, K, ref_offset, device):
    """First-pass deployed-policy closed-loop histories on policy-fit participant, with offline targets."""
    K = int(K); r = int(ref_offset)
    T = EXPECTED_T[int(participant.split("_")[1])]
    T_keep = retained_len(T, K)
    inertial = load_standardized(rotation, participant, "inertial")[:T_keep]
    visual = load_standardized(rotation, participant, "visual")[:T_keep]
    labels = repo.get_labels(participant)[:T_keep]
    ps = ParticipantSlice(rotation, participant, repo)
    diff_norm = ps.diff_norm[:T_keep]
    B = T_keep // K
    base_pre = np.zeros((B, 730), dtype=np.float32)
    delta = np.zeros((B, K), dtype=np.float64)
    hidden = new_zero_hidden(model)
    prev_age = 10
    for bi in range(B):
        b = bi * K
        h_vec = hidden[0, 0, :].detach().cpu().numpy().astype(np.float32)
        pre_age = min(prev_age + 1, 10)
        base = np.zeros((1, 730), dtype=np.float32)
        base[0, 0:128] = h_vec
        base[0, 128:728] = inertial[b]
        base[0, 728] = diff_norm[b]
        base[0, 729] = pre_age
        base_pre[bi] = base[0]
        # Offline target Delta_j from identical deployed incoming state using labels.
        losses = candidate_losses_single_block(model, inertial[b:b + K], visual[b:b + K],
                                               h_vec, prev_age, labels[b:b + K], K)
        delta[bi] = losses[int(r)] - losses
        action_arr, _ = runner.select(base, r)
        action = int(action_arr[0])
        x = torch.as_tensor(inertial[b:b + K][None, :, :], dtype=torch.float32, device=device).permute(1, 0, 2).contiguous()
        v = torch.as_tensor(visual[b:b + K][None, :, :], dtype=torch.float32, device=device).permute(1, 0, 2).contiguous()
        mask_bk = np.zeros((1, K), dtype=np.float32); mask_bk[0, action] = 1.0
        mask = torch.as_tensor(mask_bk.T, dtype=torch.float32, device=device)
        age = torch.as_tensor(block_age_matrix(K, np.array([prev_age]), np.array([action])), dtype=torch.float32, device=device)
        with torch.no_grad():
            _, hidden = model(x, v, mask, age, hidden)
        prev_age = int(min(K - 1 - action, 10))
    return base_pre, delta
