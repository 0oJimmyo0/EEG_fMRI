#!/usr/bin/env python3
"""PB-N6A real-data parity: candidate CE/utilities vs frozen PB-N4, recurrent
history vs frozen PB-N3C/PB-N4, sparse reads vs frozen PB-N5B."""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pbn6_core import *  # noqa: E402,F401,F403
from pbn3c_data import make_periodic_mask, retained_len  # noqa: E402
from pbn3c_rollout import forward_sequence_no_delay  # noqa: E402
from pbn3d_baselines import load_frozen_model  # noqa: E402
from pbn4_core import build_reference_history, candidate_losses_for_blocks, PBN4_PRIV  # noqa: E402
import run_pbn5b as p5b  # noqa: E402

ATOL_F32 = 1e-6
RTOL_F32 = 1e-5
ATOL_F64 = 1e-10


def main():
    t0 = time.time(); c0 = time.process_time()
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    dev = torch.device("cpu")
    torch.set_num_threads(8)
    rotation, seed, participant = 0, 2027, "sbj_1"
    model, _, ckpt_path = load_frozen_model(rotation, seed, device=dev)
    repo = WearDevRepository()
    refs = load_reference_params_file()["entries"]
    cases = []
    max_candidate_ce = 0.0
    max_utility = 0.0
    max_history_h = 0.0
    max_history_logits = 0.0
    max_p5b_sparse = 0.0
    max_p5b_corruption = 0.0
    exact_counts = True
    tolerance_violations = 0
    for K in (2, 3, 5, 10):
        r = int(refs[f"rotation{rotation}_seed{seed}_K{K}"]["reference_offset"])
        T = EXPECTED_T[1]
        T_keep = retained_len(T, K)
        arr = participant_arrays(rotation, participant, repo, K)
        inertial = arr["inertial"].copy(); visual = arr["visual"].copy()
        labels = arr["labels"]
        B = arr["B"]
        hist = build_reference_history(model, rotation, participant, repo, K, r, compute_targets=False)
        if hist["T_keep"] != T_keep or hist["n_blocks"] != B:
            raise RuntimeError("shape mismatch with PB-N4 reference history")
        # candidate CE / utilities against frozen PB-N4
        L_frozen = candidate_losses_for_blocks(model, hist["inertial_blocks"], hist["visual_blocks"],
                                               hist["h_before"], hist["prev_age_before"], hist["labels_blocks"], K)
        L_direct = direct_candidate_losses(model, hist["inertial_blocks"], hist["visual_blocks"],
                                           hist["h_before"], hist["prev_age_before"], hist["labels_blocks"], K)
        out = candidate_losses_and_utilities(model, hist["inertial_blocks"], hist["visual_blocks"],
                                             hist["h_before"], hist["prev_age_before"], hist["labels_blocks"], K, r)
        md_ce = max_abs_diff(L_frozen, L_direct)
        md_ce2 = max_abs_diff(L_frozen, out["L"])
        md_u = max_abs_diff(out["U"], L_frozen[:, r:r + 1] - L_frozen)
        ok_ce1, _, viol_ce1 = float_tolerance_ok(L_direct, L_frozen, atol=ATOL_F32, rtol=RTOL_F32)
        ok_ce2, _, viol_ce2 = float_tolerance_ok(out["L"], L_frozen, atol=ATOL_F32, rtol=RTOL_F32)
        ok_u, _, viol_u = float_tolerance_ok(out["U"], L_frozen[:, r:r + 1] - L_frozen, atol=ATOL_F64, rtol=1e-10)
        max_candidate_ce = max(max_candidate_ce, md_ce, md_ce2)
        max_utility = max(max_utility, md_u)
        if out["U"][:, r].tolist() != [0.0] * B:
            tolerance_violations += 1
        if not (ok_ce1 and ok_ce2 and ok_u):
            tolerance_violations += viol_ce1 + viol_ce2 + viol_u
        # recurrent history: sequential sparse closed-loop periodic offset r
        idx_mask = make_periodic_mask(T_keep, K, r)
        store = SparseVisualStore(visual, dev)
        h = torch.zeros((1, 1, 128), dtype=torch.float32)
        prev_age = 10
        logits_seq = np.zeros((T_keep, 19), dtype=np.float32)
        h_before_exp = np.zeros((B, 128), dtype=np.float32)
        prev_exp = np.zeros(B, dtype=np.int64)
        for bi in range(B):
            b = bi * K
            h_before_exp[bi] = h[0, 0, :].detach().cpu().numpy().astype(np.float32)
            prev_exp[bi] = prev_age
            lg, hnew, auth = sparse_block_forward(model, store, inertial[b:b + K], h, prev_age, r, list(range(b, b + K)))
            if auth != b + r:
                tolerance_violations += 1
            logits_seq[b:b + K] = lg
            h = hnew
            prev_age = int(prev_age_after_block(K, np.array([r]))[0])
        # compatible historical block-by-block closed-loop engine (dense model.forward per block)
        hd = torch.zeros((1, 1, 128), dtype=torch.float32)
        prevd = 10
        logits_block_dense = np.zeros((T_keep, 19), dtype=np.float32)
        h_before_block_dense = np.zeros((B, 128), dtype=np.float32)
        prev_block_dense = np.zeros(B, dtype=np.int64)
        with torch.no_grad():
            for bi in range(B):
                b = bi * K
                h_before_block_dense[bi] = hd[0, 0, :].detach().cpu().numpy().astype(np.float32)
                prev_block_dense[bi] = prevd
                mb = np.zeros((K, 1), dtype=np.float32); mb[r, 0] = 1.0
                age = block_age_matrix(K, np.array([prevd]), np.array([r]))
                lg_d, hd = model(
                    torch.as_tensor(inertial[b:b + K], dtype=torch.float32).view(K, 1, 600),
                    torch.as_tensor(visual[b:b + K], dtype=torch.float32).view(K, 1, 2048),
                    torch.as_tensor(mb, dtype=torch.float32),
                    torch.as_tensor(age, dtype=torch.float32),
                    hd,
                )
                logits_block_dense[b:b + K] = lg_d[:, 0, :].detach().cpu().numpy().astype(np.float32)
                prevd = int(prev_age_after_block(K, np.array([r]))[0])
        ok_h, _, viol_h = float_tolerance_ok(h_before_exp, h_before_block_dense, atol=ATOL_F32, rtol=RTOL_F32)
        ok_logits, _, viol_logits = float_tolerance_ok(logits_seq, logits_block_dense, atol=ATOL_F32, rtol=RTOL_F32)
        prev_equal = exact_int_equal(prev_exp, prev_block_dense)
        md_h = max_abs_diff(h_before_exp, h_before_block_dense)
        md_logits = max_abs_diff(logits_seq, logits_block_dense)
        max_history_h = max(max_history_h, md_h)
        max_history_logits = max(max_history_logits, md_logits)
        if not (prev_equal and ok_h and ok_logits) or not exact_int_equal(store.fetch_indices, [bi * K + r for bi in range(B)]):
            tolerance_violations += 1 + viol_h + viol_logits
        if store.bytes_fetched != int(B * 2048 * 4):
            tolerance_violations += 1
        # diagnostic-only reference-history chunk composition note (PB-N4 full-sequence chunking)
        hist_h_chunk_max_diff = max_abs_diff(h_before_exp, hist["h_before"])
        hist_prev_equal = exact_int_equal(prev_exp, hist["prev_age_before"])
        # deployable sequential prefix hidden vs diagnostic bulk prefix on sampled blocks
        chunk_max = 0.0; prefix_viol = 0
        sample_blocks = sorted(set(np.linspace(0, B - 1, num=min(B, 8), dtype=np.int64).tolist()))
        for bi in sample_blocks:
            bb = np.arange(bi, bi + 1)
            # reconstruct incoming h for this block from block-by-block dense reference
            h_b = torch.as_tensor(h_before_block_dense[bi], dtype=torch.float32).view(1, 1, 128)
            if bi == 0:
                pass
            # use periodic incoming state for diagnostic prefix bulk vs sequential using actual h_before
            seq = sequential_prefix_hidden(model, inertial[bi * K:(bi + 1) * K], h_before_block_dense[bi], int(prev_block_dense[bi]))
            bulk = prefix_hidden_all(model, inertial[bi * K:(bi + 1) * K].reshape(1, K, 600),
                                     h_before_block_dense[bi].reshape(1, 128), np.array([prev_block_dense[bi]]))[0]
            ok_p, md_p, vp = float_tolerance_ok(seq, bulk, atol=ATOL_F32, rtol=RTOL_F32)
            chunk_max = max(chunk_max, md_p); prefix_viol += vp
            # also compare against actual sequential periodic prefix from closed-loop state
            seq_loop = sequential_prefix_hidden(model, inertial[bi * K:(bi + 1) * K], h_before_exp[bi], int(prev_exp[bi]))
            ok_p2, md_p2, vp2 = float_tolerance_ok(seq_loop, seq, atol=ATOL_F32, rtol=RTOL_F32)
            chunk_max = max(chunk_max, md_p2); prefix_viol += vp2
        if prefix_viol != 0:
            tolerance_violations += prefix_viol
        # PB-N5B sparse parity on the same periodic schedule
        idx = np.where(idx_mask == 1, np.arange(T_keep, dtype=np.int64), -1)
        store_p5b = p5b.SparseVisualStore(visual, dev)
        p5b_logits, p5b_hidden, p5b_inbytes = p5b.sparse_forward_sequence(model, inertial, store_p5b, idx, dev, chunk_rows=128)
        store_ours = SparseVisualStore(visual, dev)
        ours = sparse_forward_sequence_index(model, inertial, store_ours, idx, dev, chunk_rows=128)
        logits_dense_full, _ = forward_sequence_no_delay(model, inertial, visual, idx_mask, chunk_rows=128)
        ok_full, md_full, viol_full = float_tolerance_ok(ours["logits"], logits_dense_full, atol=ATOL_F32, rtol=RTOL_F32)
        if not ok_full:
            tolerance_violations += viol_full
        md_p5b = max_abs_diff(ours["logits"], p5b_logits)
        ok_p5b, _, viol_p5b = float_tolerance_ok(ours["logits"], p5b_logits, atol=ATOL_F32, rtol=RTOL_F32)
        max_p5b_sparse = max(max_p5b_sparse, md_p5b)
        if not ok_p5b:
            tolerance_violations += viol_p5b
        if sorted(store_ours.fetch_indices) != sorted([bi * K + r for bi in range(B)]):
            tolerance_violations += 1
        # unacquired visual corruption invariance for both PB-N5B & our sparse path
        auth_rows = sorted(set(store_p5b.fetch_indices))
        v_bad = visual.copy(); mask_bad = np.ones(T_keep, dtype=bool); mask_bad[auth_rows] = False; v_bad[mask_bad] = np.nan
        store_p5b_bad = p5b.SparseVisualStore(v_bad, dev)
        p5b_logits_bad, _, _ = p5b.sparse_forward_sequence(model, inertial, store_p5b_bad, idx, dev, chunk_rows=128)
        store_ours_bad = SparseVisualStore(v_bad, dev)
        ours_bad = sparse_forward_sequence_index(model, inertial, store_ours_bad, idx, dev, chunk_rows=128)
        md_corr = max(max_abs_diff(p5b_logits_bad, p5b_logits), max_abs_diff(ours_bad["logits"], ours["logits"]))
        ok_corr, _, viol_corr = float_tolerance_ok(ours_bad["logits"], ours["logits"], atol=ATOL_F32, rtol=RTOL_F32)
        ok_corr2, _, viol_corr2 = float_tolerance_ok(p5b_logits_bad, p5b_logits, atol=ATOL_F32, rtol=RTOL_F32)
        max_p5b_corruption = max(max_p5b_corruption, md_corr)
        if not (ok_corr and ok_corr2) or not np.isfinite(ours_bad["logits"]).all():
            tolerance_violations += 1 + viol_corr + viol_corr2
        cases.append({
            "K": K, "rotation": rotation, "seed": seed, "participant_kind": "development_member",
            "reference_offset": r, "n_blocks": int(B), "T_keep": int(T_keep),
            "candidate_ce_max_abs_diff_frozen_vs_direct": float(md_ce),
            "candidate_ce_max_abs_diff_frozen_vs_reconstruction": float(md_ce2),
            "utility_max_abs_diff": float(md_u),
            "block_recurrence_h_before_max_abs_diff_vs_compatible_dense_block_engine": float(md_h),
            "block_recurrence_prev_age_exact": bool(prev_equal),
            "block_recurrence_logits_max_abs_diff_vs_compatible_dense_block_engine": float(md_logits),
            "prefix_bulk_vs_sequential_max_abs_diff": float(chunk_max),
            "pb_n4_reference_history_chunking_h_before_max_abs_diff_note": float(hist_h_chunk_max_diff),
            "pb_n4_reference_history_prev_age_exact": bool(hist_prev_equal),
            "sparse_fetch_indices_exact": bool(exact_int_equal(store.fetch_indices, [bi * K + r for bi in range(B)])),
            "sparse_visual_bytes": int(store.bytes_fetched),
            "sparse_authorized_rows": int(B),
            "sparse_full_sequence_vs_dense_full_sequence_max_abs_diff": float(md_full),
            "pbn5b_sparse_logit_max_abs_diff": float(md_p5b),
            "pbn5b_unacquired_visual_corruption_max_abs_diff": float(md_corr),
        })
    ok = tolerance_violations == 0
    rec = {
        "schema": "cmj-pbn6a-verification-receipt-v1",
        "stage": "PB-N6A — Candidate and prefix reconstruction",
        "status": "VERIFIED" if ok else "FAILED",
        "checks": {
            "candidate_ce_vs_pbn4_tolerance": bool(tolerance_violations == 0),
            "utilities_vs_pbn4_tolerance": bool(tolerance_violations == 0),
            "recurrent_history_vs_pbn3c_pbn4_tolerance": bool(tolerance_violations == 0 and all(c["block_recurrence_prev_age_exact"] for c in cases)),
            "sparse_reads_vs_pbn5b_tolerance": bool(tolerance_violations == 0),
            "unacquired_visual_corruption_invariance_tolerance": bool(tolerance_violations == 0),
            "authorized_fetch_exact": bool(all(c["sparse_fetch_indices_exact"] for c in cases)),
            "tolerance_violations_zero": bool(tolerance_violations == 0),
        },
        "max_observed_errors": {
            "candidate_ce_max_abs_diff": float(max_candidate_ce),
            "utility_max_abs_diff": float(max_utility),
            "history_h_before_max_abs_diff": float(max_history_h),
            "history_logits_max_abs_diff": float(max_history_logits),
            "pbn5b_sparse_logits_max_abs_diff": float(max_p5b_sparse),
            "pbn5b_corruption_max_abs_diff": float(max_p5b_corruption),
        },
        "tolerances": {"float32_compatible_atol": ATOL_F32, "float32_compatible_rtol": RTOL_F32,
                       "float64_aggregate_atol": ATOL_F64, "history_logits_atol": 1e-5},
        "tolerance_violations": int(tolerance_violations),
        "cases": cases,
        "scope_note": "Representative rotation0/seed2027 development participant; exhaustive synthetic K=2..6 in unit tests; frozen PB-N4 checkpoint/config unchanged.",
        "checkpoint_sha256": sha256_file(ckpt_path),
        "reference_params_sha256": sha256_file(REF_PARAMS_PATH) if "REF_PARAMS_PATH" in globals() else sha256_file("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3d/reference_policy_params.json"),
        "wall_seconds": time.time() - t0,
        "process_cpu_seconds": time.process_time() - c0,
    }
    out = os.path.join(HERE, "CMJ_PBN6A_VERIFICATION_RECEIPT.json")
    with open(out, "w") as f:
        json.dump(rec, f, indent=2); f.write("\n")
    print("N6A_VERIFY", rec["status"], rec["max_observed_errors"], "wall", round(rec["wall_seconds"], 2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
