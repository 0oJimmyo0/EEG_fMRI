#!/usr/bin/env python3
"""PB-N3D matched-budget baseline controllers on frozen PB-N3C backbones."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import json
import math
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PBN3C_DIR = os.path.abspath(os.path.join(HERE, "..", "pbn3c"))
PBN3B_DIR = os.path.abspath(os.path.join(HERE, "..", "pbn3b"))
for d in (HERE, PBN3C_DIR, PBN3B_DIR):
    if d not in sys.path:
        sys.path.insert(0, d)

from pbn3c_model import TemporalBackbone  # noqa: E402
from pbn3c_rollout import forward_sequence_no_delay, forward_sequence_with_visual_index, new_zero_hidden, step_model  # noqa: E402
from pbn3c_data import (  # noqa: E402
    PBN3C_PRIV, load_standardized, make_full_visual_mask, make_inertial_only_mask,
    make_periodic_mask, pre_acquisition_age_from_mask, retained_len,
)
from pbn3c_metrics import evaluate_logits, entropy_from_logits, cross_entropy_mean  # noqa: E402
from pbn3b_data import EXPECTED_T, WearDevRepository, rotations  # noqa: E402

PBN3D_PRIV = os.path.join(PBN3C_PRIV.replace("pbn3c", "pbn3d"))


def load_frozen_model(rotation: int, seed: int, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    ckpt_path = os.path.join(PBN3C_PRIV, "models", f"rotation{rotation}_seed{seed}.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = TemporalBackbone(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt, ckpt_path


class ParticipantSlice:
    def __init__(self, rotation: int, participant: str, repo: WearDevRepository):
        self.participant = participant
        self.T = EXPECTED_T[int(participant.split("_")[1])]
        self.inertial = load_standardized(rotation, participant, "inertial")
        self.visual = load_standardized(rotation, participant, "visual")
        self.labels = repo.get_labels(participant)
        prev = self.inertial[:-1]
        curr = self.inertial[1:]
        diffs = np.linalg.norm(curr.astype(np.float64) - prev.astype(np.float64), axis=1)
        self.diff_norm = np.concatenate([np.zeros(1, dtype=np.float64), diffs]).astype(np.float64)


def metrics_from_logits_and_schedule(logits, labels, keep_len, visual_count, controller_overhead=None, elapsed_s=None):
    met = evaluate_logits(logits, labels, keep_len=keep_len)
    met.update({
        "visual_count": int(visual_count),
        "visual_reads_per_1000_rows": float(1000.0 * visual_count / int(keep_len)),
        "visual_acquisition_rate": float(visual_count / int(keep_len)),
        "controller_overhead": controller_overhead or {},
    })
    if elapsed_s is not None:
        met["evaluation_rows_per_second"] = float(int(keep_len) / max(1e-9, elapsed_s))
    return met


def run_fixed_periodic(model, ps: ParticipantSlice, K: int, offset: int):
    keep_len = retained_len(ps.T, K)
    mask = make_periodic_mask(ps.T, K, offset)[:keep_len]
    t0 = time.time()
    logits, _ = forward_sequence_no_delay(model, ps.inertial[:keep_len], ps.visual[:keep_len], mask, chunk_rows=128)
    elapsed = time.time() - t0
    vc = int(mask.sum())
    return metrics_from_logits_and_schedule(
        logits, ps.labels, keep_len, vc,
        {"type": "fixed_periodic", "decision_steps": int(keep_len // K), "acquisition_events": vc,
         "candidate_forward_evals": 0, "wall_seconds": elapsed}, elapsed)


def run_signal_heuristic(model, ps: ParticipantSlice, K: int, threshold: float):
    keep_len = retained_len(ps.T, K)
    diff = ps.diff_norm[:keep_len]
    idx = np.full(keep_len, -1, dtype=np.int64)
    probes = 0
    blocks = keep_len // K
    for b in range(0, keep_len, K):
        chosen = None
        for r in range(b, b + K):
            probes += 1
            if r == b + K - 1:
                chosen = r
                break
            if diff[r] > threshold:
                chosen = r
                break
        idx[chosen] = chosen
    t0 = time.time()
    logits, _ = forward_sequence_with_visual_index(model, ps.inertial[:keep_len], ps.visual[:keep_len], idx, chunk_rows=128)
    elapsed = time.time() - t0
    vc = int((idx >= 0).sum())
    return metrics_from_logits_and_schedule(
        logits, ps.labels, keep_len, vc,
        {"type": "signal_change", "threshold": float(threshold), "decision_steps": int(blocks),
         "rows_scanned": int(probes), "acquisition_events": vc, "candidate_forward_evals": 0,
         "wall_seconds": elapsed}, elapsed)


def run_entropy_heuristic(model, ps: ParticipantSlice, K: int, threshold: float, device):
    keep_len = retained_len(ps.T, K)
    logits_out = np.zeros((keep_len, 19), dtype=np.float32)
    hidden = new_zero_hidden(model)
    prev_age = 10
    probes = 0
    acquisitions = 0
    t0 = time.time()
    for b in range(0, keep_len, K):
        chosen = None
        for r in range(b, b + K):
            pre_age = min(prev_age + 1, 10)
            if r == b + K - 1:
                chosen = r
                break
            cand_logits, cand_hidden = step_model(model, ps.inertial[r], None, 0, pre_age, hidden)
            probes += 1
            ent = float(entropy_from_logits(cand_logits)[0])
            if ent > threshold:
                chosen = r
                break
            # Commit no-visual row r and continue sequential scan.
            logits_out[r] = cand_logits
            hidden = cand_hidden
            prev_age = pre_age
        # Acquire at current row chosen from incoming state before that row.
        act_logits, hidden = step_model(model, ps.inertial[chosen], ps.visual[chosen], 1, 0, hidden)
        logits_out[chosen] = act_logits
        acquisitions += 1
        prev_age = 0
        # Process remaining rows in the complete block without visual observation.
        for rr in range(chosen + 1, b + K):
            pre_rr = min(prev_age + 1, 10)
            rr_logits, hidden = step_model(model, ps.inertial[rr], None, 0, pre_rr, hidden)
            logits_out[rr] = rr_logits
            prev_age = pre_rr
    elapsed = time.time() - t0
    met = evaluate_logits(logits_out, ps.labels, keep_len=keep_len)
    met.update({
        "visual_count": int(acquisitions),
        "visual_reads_per_1000_rows": float(1000.0 * acquisitions / keep_len),
        "visual_acquisition_rate": float(acquisitions / keep_len),
        "controller_overhead": {"type": "entropy", "threshold": float(threshold), "decision_steps": int(keep_len // K),
                                "entropy_probes": int(probes), "acquisition_events": int(acquisitions),
                                "candidate_forward_evals": int(probes), "wall_seconds": elapsed},
        "evaluation_rows_per_second": float(keep_len / max(1e-9, elapsed)),
    })
    return met

def compute_thresholds_and_offsets(model, rotation: int, seed: int, K: int, repo: WearDevRepository, policy_slices):
    """Policy-fit only threshold/reference offset selection."""
    # Signal threshold pooled all rows policy_fit (same across K, recomputed deterministically).
    diff_all = np.concatenate([ps.diff_norm for ps in policy_slices.values()])
    signal_thr = float(np.percentile(diff_all, 75, method="linear"))
    # Entropy threshold from separate inertial-only rollout over all rows policy_fit.
    ent_all = []
    for p, ps in policy_slices.items():
        mask = make_inertial_only_mask(ps.T)
        logits, _ = forward_sequence_no_delay(model, ps.inertial, ps.visual, mask, chunk_rows=128)
        ent_all.append(entropy_from_logits(logits))
    ent_thr = float(np.percentile(np.concatenate(ent_all), 75, method="linear"))
    offset_scores = {}
    for off in range(K):
        ces = []
        for p, ps in policy_slices.items():
            met = run_fixed_periodic(model, ps, K, off)
            ces.append(met["ce"])
        offset_scores[str(off)] = float(np.mean(ces))
    best_off = min(range(K), key=lambda off: (offset_scores[str(off)], off))
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([2042, int(rotation), int(seed), int(K)])))
    random_offsets = [int(x) for x in rng.integers(0, K, size=10)]
    return {
        "rotation": int(rotation), "seed": int(seed), "K": int(K),
        "policy_fit_group": list(policy_slices.keys()),
        "signal_threshold_policyfit_q75": signal_thr,
        "entropy_threshold_policyfit_q75": ent_thr,
        "fixed_offset_policyfit_ce": offset_scores,
        "reference_offset": int(best_off),
        "uniform_random_offsets_10_replicates": random_offsets,
    }
