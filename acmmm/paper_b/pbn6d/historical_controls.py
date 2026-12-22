#!/usr/bin/env python3
"""PB-N6D historical/frozen controls and label-informed oracle collectors."""
from __future__ import annotations

import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
P6A = os.path.abspath(os.path.join(HERE, "..", "pbn6a"))
P6C = os.path.abspath(os.path.join(HERE, "..", "pbn6c"))
for p in (P6A, P6C, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
from pbn6_core import *  # noqa: E402,F401,F403
from pbn6_policy_core import transition_diagnostics  # noqa: E402
from pbn3c_metrics import evaluate_logits, entropy_from_logits  # noqa: E402
from pbn4_core import PolicyRunner, load_policy, block_age_matrix, prev_age_after_block, PBN4_PRIV  # noqa: E402
from pbn3d_baselines import (  # noqa: E402
    run_fixed_periodic, run_signal_heuristic, run_entropy_heuristic, load_frozen_model,
    compute_thresholds_and_offsets,
)
from pbn3c_data import make_periodic_mask  # noqa: E402


def simple_metrics(logits: np.ndarray, labels: np.ndarray) -> dict:
    met = evaluate_logits(logits, labels)
    return {k: float(met[k]) for k in ("ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18", "n_rows")}


def action_diagnostics(actions: np.ndarray, K: int, B: int) -> dict:
    counts = np.bincount(np.asarray(actions, dtype=np.int64), minlength=int(K)).astype(np.int64)
    return {
        "offset_counts": counts.tolist(),
        "offset_distribution": (counts.astype(np.float64) / max(1, B)).tolist(),
        "forced_final_fraction": float(counts[K - 1] / B) if B else None,
    }


def periodic_collect(model, rotation: int, participant: str, repo: WearDevRepository, K: int,
                     offset: int, device, logits_out_path: str = None, actions_out_path: str = None) -> dict:
    arr = participant_arrays(rotation, participant, repo, K)
    K = int(K); T_keep = arr["T_keep"]; B = arr["B"]
    mask = make_periodic_mask(T_keep, K, int(offset))
    idx = np.where(mask == 1, np.arange(T_keep, dtype=np.int64), -1)
    store = SparseVisualStore(arr["visual"], device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = sparse_forward_sequence_index(model, arr["inertial"], store, idx, device, chunk_rows=128)
    elapsed = time.perf_counter() - t0
    logits = out["logits"]
    labels = arr["labels"]
    met = simple_metrics(logits, labels)
    actions = np.full(B, int(offset), dtype=np.int64)
    ad = action_diagnostics(actions, K, B)
    expected_auth = [bi * K + int(offset) for bi in range(B)]
    sparse_acc = {
        "visual_count": int(B), "one_authorized_read_per_block": True,
        "visual_rows_fetched": int(len(store.fetch_indices)), "visual_feature_bytes_fetched": int(store.bytes_fetched),
        "expected_authorized_bytes_cached_float32": int(B * 2048 * 4),
        "fetch_indices_authorized_exact": bool(list(store.fetch_indices) == expected_auth and store.proj_rows == B and store.proj_calls == B),
        "fetch_calls": int(store.fetch_calls), "projection_rows": int(store.proj_rows), "projection_calls": int(store.proj_calls),
    }
    if logits_out_path:
        os.makedirs(os.path.dirname(logits_out_path), exist_ok=True); np.save(logits_out_path, logits.astype(np.float32))
    if actions_out_path:
        os.makedirs(os.path.dirname(actions_out_path), exist_ok=True); np.save(actions_out_path, actions)
    return {
        "metrics": met, "visual_count": int(B), "n_rows": int(T_keep),
        **ad, "actions": actions.tolist(),
        "sparse_accounting": sparse_acc,
        "controller_overhead": {"mode": "frozen_optimized_periodic", "decision_blocks": int(B), "total_wall_seconds": float(elapsed)},
        "transition_diagnostics": transition_diagnostics(logits, labels, K),
    }


def signal_collect(model, rotation: int, participant: str, repo: WearDevRepository, K: int,
                   threshold: float, device, logits_out_path: str = None, actions_out_path: str = None) -> dict:
    arr = participant_arrays(rotation, participant, repo, K)
    K = int(K); T_keep = arr["T_keep"]; B = arr["B"]
    diff = arr["diff_norm"]
    idx = np.full(T_keep, -1, dtype=np.int64)
    actions = np.zeros(B, dtype=np.int64)
    probes = 0
    for bi in range(B):
        b = bi * K; chosen = b + K - 1
        for r in range(b, b + K):
            probes += 1
            if r == b + K - 1 or diff[r] > threshold:
                chosen = r; break
        idx[chosen] = chosen
        actions[bi] = chosen - b
    store = SparseVisualStore(arr["visual"], device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = sparse_forward_sequence_index(model, arr["inertial"], store, idx, device, chunk_rows=128)
    elapsed = time.perf_counter() - t0
    logits = out["logits"]; labels = arr["labels"]
    met = simple_metrics(logits, labels); ad = action_diagnostics(actions, K, B)
    expected_auth = [bi * K + int(actions[bi]) for bi in range(B)]
    sparse_acc = {
        "visual_count": int(B), "one_authorized_read_per_block": True,
        "visual_rows_fetched": int(len(store.fetch_indices)), "visual_feature_bytes_fetched": int(store.bytes_fetched),
        "expected_authorized_bytes_cached_float32": int(B * 2048 * 4),
        "fetch_indices_authorized_exact": bool(list(store.fetch_indices) == expected_auth and store.proj_rows == B),
        "fetch_calls": int(store.fetch_calls), "projection_rows": int(store.proj_rows), "projection_calls": int(store.proj_calls),
    }
    if logits_out_path:
        os.makedirs(os.path.dirname(logits_out_path), exist_ok=True); np.save(logits_out_path, logits.astype(np.float32))
    if actions_out_path:
        os.makedirs(os.path.dirname(actions_out_path), exist_ok=True); np.save(actions_out_path, actions)
    return {
        "metrics": met, "visual_count": int(B), "n_rows": int(T_keep), **ad, "actions": actions.tolist(),
        "sparse_accounting": sparse_acc,
        "controller_overhead": {"mode": "frozen_signal_change", "threshold": float(threshold), "decision_blocks": int(B),
                                "rows_scanned": int(probes), "total_wall_seconds": float(elapsed)},
        "transition_diagnostics": transition_diagnostics(logits, labels, K),
    }


def entropy_collect(model, rotation: int, participant: str, repo: WearDevRepository, K: int,
                    threshold: float, device, logits_out_path: str = None, actions_out_path: str = None) -> dict:
    """Exact frozen PB-N3D entropy heuristic with sparse fetch accounting and logits collection."""
    arr = participant_arrays(rotation, participant, repo, K)
    K = int(K); T_keep = arr["T_keep"]; B = arr["B"]
    inertial = arr["inertial"]; visual = arr["visual"]; labels = arr["labels"]
    store = SparseVisualStore(visual, device)
    logits_out = np.zeros((T_keep, 19), dtype=np.float32)
    actions = np.zeros(B, dtype=np.int64)
    hidden = torch.zeros((1, 1, 128), dtype=torch.float32, device=device)
    prev_age = 10; probes = 0; acquisitions = 0
    t0 = time.perf_counter()

    # Implement with local manual forward to expose both logits and hidden exactly as step_model.
    def step_no_read(row_idx, age_val, h):
        x = torch.as_tensor(inertial[row_idx], dtype=torch.float32, device=device).view(1, 1, 600)
        v = torch.zeros((1, 1, model.proj_dim), dtype=torch.float32, device=device)
        m = torch.zeros((1, 1), dtype=torch.bool, device=device)
        logits, hnew, _ = forward_embeddings(
            model, x, v, m,
            torch.tensor([[float(age_val)]], dtype=torch.float32, device=device), h,
        )
        return logits[0, 0, :].detach().cpu().numpy().astype(np.float32), hnew

    def step_acquire(row_idx, abs_vis_idx, age_val, h):
        x = torch.as_tensor(inertial[row_idx], dtype=torch.float32, device=device).view(1, 1, 600)
        vrow = sparse_project_visual(model, store, [int(abs_vis_idx)])
        v = vrow.view(1, 1, model.proj_dim)
        m = torch.ones((1, 1), dtype=torch.bool, device=device)
        logits, hnew, _ = forward_embeddings(
            model, x, v, m,
            torch.tensor([[float(age_val)]], dtype=torch.float32, device=device), h,
        )
        return logits[0, 0, :].detach().cpu().numpy().astype(np.float32), hnew

    with torch.no_grad():
        for bi in range(B):
            b = bi * K; chosen = None
            for r in range(b, b + K):
                pre_age = min(prev_age + 1, 10)
                if r == b + K - 1:
                    chosen = r; break
                cand_logits, cand_hidden = step_no_read(r, pre_age, hidden)
                probes += 1
                ent = float(entropy_from_logits(cand_logits[None, :])[0])
                if ent > threshold:
                    chosen = r; break
                logits_out[r] = cand_logits
                hidden = cand_hidden; prev_age = pre_age
            act_logits, hidden = step_acquire(chosen, chosen, 0, hidden)
            logits_out[chosen] = act_logits; acquisitions += 1; actions[bi] = chosen - b
            prev_age = 0
            for rr in range(chosen + 1, b + K):
                pre_rr = min(prev_age + 1, 10)
                rr_logits, hidden = step_no_read(rr, pre_rr, hidden)
                logits_out[rr] = rr_logits; prev_age = pre_rr
    elapsed = time.perf_counter() - t0
    met = simple_metrics(logits_out, labels); ad = action_diagnostics(actions, K, B)
    expected_auth = [bi * K + int(actions[bi]) for bi in range(B)]
    sparse_acc = {
        "visual_count": int(B), "one_authorized_read_per_block": True,
        "visual_rows_fetched": int(len(store.fetch_indices)), "visual_feature_bytes_fetched": int(store.bytes_fetched),
        "expected_authorized_bytes_cached_float32": int(B * 2048 * 4),
        "fetch_indices_authorized_exact": bool(list(store.fetch_indices) == expected_auth and store.proj_rows == B),
        "fetch_calls": int(store.fetch_calls), "projection_rows": int(store.proj_rows), "projection_calls": int(store.proj_calls),
    }
    if logits_out_path:
        os.makedirs(os.path.dirname(logits_out_path), exist_ok=True); np.save(logits_out_path, logits_out.astype(np.float32))
    if actions_out_path:
        os.makedirs(os.path.dirname(actions_out_path), exist_ok=True); np.save(actions_out_path, actions)
    return {
        "metrics": met, "visual_count": int(B), "n_rows": int(T_keep), **ad, "actions": actions.tolist(),
        "sparse_accounting": sparse_acc,
        "controller_overhead": {"mode": "frozen_entropy", "threshold": float(threshold), "decision_blocks": int(B),
                                "entropy_probes": int(probes), "acquisition_events": int(acquisitions),
                                "total_wall_seconds": float(elapsed)},
        "transition_diagnostics": transition_diagnostics(logits_out, labels, K),
    }


def pbn4_policy_collect(model, policy_name: str, rotation: int, seed: int, participant: str,
                        repo: WearDevRepository, K: int, ref_offset: int, device,
                        logits_out_path: str = None, actions_out_path: str = None) -> dict:
    arr = participant_arrays(rotation, participant, repo, K)
    K = int(K); T_keep = arr["T_keep"]; B = arr["B"]
    pol_path = os.path.join(PBN4_PRIV, "policies", f"rotation{rotation}", f"seed{seed}", f"K{K}", f"{policy_name}.pt")
    policy = load_policy(pol_path)
    runner = PolicyRunner(policy, device)
    store = SparseVisualStore(arr["visual"], device)
    logits_out = np.zeros((T_keep, 19), dtype=np.float32); actions = np.zeros(B, dtype=np.int64)
    hidden = torch.zeros((1, 1, 128), dtype=torch.float32, device=device)
    prev_age = 10; select_time = 0.0; exec_time = 0.0; queries = 0
    inertial = arr["inertial"]; diff = arr["diff_norm"]
    for bi in range(B):
        b = bi * K; pre_age = min(prev_age + 1, 10)
        base = np.zeros((1, 730), dtype=np.float32)
        base[0, 0:128] = hidden[0, 0, :].detach().cpu().numpy().astype(np.float32)
        base[0, 128:728] = inertial[b]
        base[0, 728] = float(diff[b]); base[0, 729] = float(pre_age)
        t0 = time.perf_counter()
        act_arr, _ = runner.select(base, ref_offset)
        select_time += time.perf_counter() - t0
        action = int(act_arr[0]); actions[bi] = action; queries += 1
        t1 = time.perf_counter()
        lg, hnew, auth = sparse_block_forward(model, store, inertial[b:b + K], hidden, prev_age, action, list(range(b, b + K)))
        exec_time += time.perf_counter() - t1
        if auth != b + action: raise RuntimeError("pbn4 sparse auth mismatch")
        logits_out[b:b + K] = lg; hidden = hnew; prev_age = int(prev_age_after_block(K, np.array([action]))[0])
    met = simple_metrics(logits_out, arr["labels"]); ad = action_diagnostics(actions, K, B)
    expected_auth = [bi * K + int(actions[bi]) for bi in range(B)]
    sparse_acc = {
        "visual_count": int(B), "one_authorized_read_per_block": True,
        "visual_rows_fetched": int(len(store.fetch_indices)), "visual_feature_bytes_fetched": int(store.bytes_fetched),
        "expected_authorized_bytes_cached_float32": int(B * 2048 * 4),
        "fetch_indices_authorized_exact": bool(list(store.fetch_indices) == expected_auth and store.proj_rows == B),
        "fetch_calls": int(store.fetch_calls), "projection_rows": int(store.proj_rows), "projection_calls": int(store.proj_calls),
    }
    if logits_out_path:
        os.makedirs(os.path.dirname(logits_out_path), exist_ok=True); np.save(logits_out_path, logits_out.astype(np.float32))
    if actions_out_path:
        os.makedirs(os.path.dirname(actions_out_path), exist_ok=True); np.save(actions_out_path, actions)
    return {
        "metrics": met, "visual_count": int(B), "n_rows": int(T_keep), **ad, "actions": actions.tolist(),
        "sparse_accounting": sparse_acc,
        "controller_overhead": {"mode": f"frozen_PBN4_{policy_name}", "decision_blocks": int(B),
                                "decision_queries": int(queries),
                                "controller_query_wall_seconds": float(select_time),
                                "block_execution_wall_seconds": float(exec_time),
                                "total_wall_seconds": float(select_time + exec_time)},
        "transition_diagnostics": transition_diagnostics(logits_out, arr["labels"], K),
    }


def oracle_candidate_losses_block(model, ib: np.ndarray, vb: np.ndarray, hidden: torch.Tensor,
                                  prev_age: int, labels: np.ndarray, K: int, device) -> np.ndarray:
    K = int(K)
    x = torch.as_tensor(ib, dtype=torch.float32, device=device).view(K, 1, 600).expand(K, K, 600).contiguous()
    v = torch.as_tensor(vb, dtype=torch.float32, device=device).view(K, 1, 2048).expand(K, K, 2048).contiguous()
    mask = torch.eye(K, dtype=torch.bool, device=device).T.contiguous()  # rows seq r, batch candidate j = [r==j]? eye[r,j]=1 yes
    # torch.eye gives [row, col]; want shape seq,batch where mask[r,j]=1 iff r==j => eye(K)
    mask = torch.eye(K, dtype=torch.bool, device=device)
    age = block_age_matrix(K, np.full(K, int(prev_age), dtype=np.int64), np.arange(K, dtype=np.int64)).astype(np.float32)
    age_t = torch.as_tensor(age, dtype=torch.float32, device=device)  # K rows, K candidates
    h0 = hidden.view(1, 1, hidden.shape[-1]).expand(1, K, hidden.shape[-1]).contiguous()
    with torch.no_grad():
        logits, _ = model(x, v, mask.to(torch.float32), age_t, h0)  # seq K, batch K, 19
    lg = logits.permute(1, 0, 2).detach().cpu().numpy().astype(np.float64)  # B=candidate K, seq K, 19
    y = np.broadcast_to(np.asarray(labels, dtype=np.int64)[None, :], (K, K))
    mx = lg.max(axis=2, keepdims=True); sh = lg - mx
    logp = sh - np.log(np.exp(sh).sum(axis=2, keepdims=True))
    vals = -np.take_along_axis(logp, y[:, :, None], axis=2)[:, :, 0]
    return vals.mean(axis=1)  # candidate losses L_j


def oracle_collect(model, rotation: int, participant: str, repo: WearDevRepository, K: int,
                   device, logits_out_path: str = None, actions_out_path: str = None) -> dict:
    arr = participant_arrays(rotation, participant, repo, K)
    K = int(K); T_keep = arr["T_keep"]; B = arr["B"]
    store = SparseVisualStore(arr["visual"], device)
    inertial = arr["inertial"]; visual = arr["visual"]; labels = arr["labels"]
    logits_out = np.zeros((T_keep, 19), dtype=np.float32); actions = np.zeros(B, dtype=np.int64)
    hidden = torch.zeros((1, 1, 128), dtype=torch.float32, device=device)
    prev_age = 10; oracle_time = 0.0; exec_time = 0.0
    for bi in range(B):
        b = bi * K
        ib = inertial[b:b + K]; vb = visual[b:b + K]; lb = labels[b:b + K]
        t0 = time.perf_counter()
        losses = oracle_candidate_losses_block(model, ib, vb, hidden, prev_age, lb, K, device)
        action = earliest_argmin(losses)
        oracle_time += time.perf_counter() - t0
        actions[bi] = action
        t1 = time.perf_counter()
        lg, hnew, auth = sparse_block_forward(model, store, ib, hidden, prev_age, action, list(range(b, b + K)))
        exec_time += time.perf_counter() - t1
        if auth != b + action: raise RuntimeError("oracle sparse auth mismatch")
        logits_out[b:b + K] = lg; hidden = hnew; prev_age = int(prev_age_after_block(K, np.array([action]))[0])
    met = simple_metrics(logits_out, labels); ad = action_diagnostics(actions, K, B)
    expected_auth = [bi * K + int(actions[bi]) for bi in range(B)]
    sparse_acc = {
        "visual_count": int(B), "one_authorized_read_per_block": True,
        "visual_rows_fetched": int(len(store.fetch_indices)), "visual_feature_bytes_fetched": int(store.bytes_fetched),
        "expected_authorized_bytes_cached_float32": int(B * 2048 * 4),
        "fetch_indices_authorized_exact": bool(list(store.fetch_indices) == expected_auth and store.proj_rows == B),
        "fetch_calls": int(store.fetch_calls), "projection_rows": int(store.proj_rows), "projection_calls": int(store.proj_calls),
    }
    if logits_out_path:
        os.makedirs(os.path.dirname(logits_out_path), exist_ok=True); np.save(logits_out_path, logits_out.astype(np.float32))
    if actions_out_path:
        os.makedirs(os.path.dirname(actions_out_path), exist_ok=True); np.save(actions_out_path, actions)
    return {
        "metrics": met, "visual_count": int(B), "n_rows": int(T_keep), **ad, "actions": actions.tolist(),
        "sparse_accounting": sparse_acc,
        "controller_overhead": {"mode": "label_informed_min_block_ce_oracle_diagnostic_only",
                                "decision_blocks": int(B), "oracle_scoring_wall_seconds": float(oracle_time),
                                "block_execution_wall_seconds": float(exec_time), "total_wall_seconds": float(oracle_time + exec_time)},
        "transition_diagnostics": transition_diagnostics(logits_out, labels, K),
        "diagnostic_only": True,
    }
