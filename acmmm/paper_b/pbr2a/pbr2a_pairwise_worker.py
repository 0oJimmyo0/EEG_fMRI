#!/usr/bin/env python3
"""PB-R2A Task 2 pairwise foreground AUROC worker (historical A/C/E/F logits)."""
from __future__ import annotations

import argparse
import hashlib
import os
import resource
import time

import numpy as np

import pbr2a_common as C
import pbr1a_common as A
import pbr1a_preprocess as PR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    args = ap.parse_args()
    rotation = int(args.rotation)
    if rotation < 0 or rotation >= C.N_ROTATIONS:
        raise ValueError("invalid rotation")
    t0 = time.perf_counter(); c0 = time.process_time()
    proto = C.verify_protocol()
    proto_sha = C.sha256_file(C.PROTOCOL_PATH)
    out_dir = os.path.join(C.PBR2A_PRIVATE, "pairwise")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"rot{rotation}.json")
    if os.path.isfile(out_json):
        old = C.load_json(out_json)
        if old.get("protocol_sha256") == proto_sha and int(old.get("rotation", -1)) == rotation:
            print(f"PBR2A_PAIRWISE_SKIP rotation={rotation}", flush=True)
            return
    roles = A.rotation_roles(rotation)
    anchors = roles["paired_anchor"]; eval_ps = roles["eval"]
    annotations = A.load_annotations()
    labels_by_p = {p: A.midpoint_labels(p, annotations) for p in C.PARTICIPANTS}
    labels_eval = {p: labels_by_p[p] for p in eval_ps}
    p1cr_rot = C.load_json(os.path.join(C.PBR1CR_PRIVATE, "rotations", f"rot{rotation}.json"))
    p1d_rot = C.load_json(os.path.join(C.PBR1D_PRIVATE, "rotations", f"rot{rotation}.json"))
    p1e_rot = C.load_json(os.path.join(C.PBR1E_PRIVATE, "rotations", f"rot{rotation}.json"))
    orig_cells = {}
    corr_cells = {}
    for cell in p1cr_rot["reused_original_cells"]:
        if cell.get("method") == C.ORIGINAL_METHOD and cell.get("teacher_variant", "original") == "original":
            orig_cells[(cell["condition_key"], cell["teacher_representation"], cell["student_representation"])] = cell
    for cell in p1cr_rot["new_cells"]:
        if cell.get("method") == C.ORIGINAL_METHOD and cell.get("teacher_variant") == C.CORRECTED_VARIANT:
            corr_cells[(cell["condition_key"], cell["teacher_representation"], cell["student_representation"])] = cell
    p1br_models = np.load(os.path.join(C.PBR1BR_PRIVATE, "models", f"rot{rotation}.npz"))
    p1cr_models = np.load(os.path.join(C.PBR1CR_PRIVATE, "models", f"rot{rotation}.npz"))
    imu_pool_raw = []
    for p in roles["imu_only"]:
        raw = np.load(A.feature_path(p, "inertial"), allow_pickle=False)
        imu_pool_raw.append(np.asarray(raw[::2, :], dtype=np.float64)); del raw
    # Verify inherited pool shape convention: PB-R1A workers use [::2] of all raw rows? Preserve exact inherited fit from PB1E:
    # PB1E used raw[::2] -> sampled rows? Check pbr1e worker used raw[::2] for pool; yes.
    pre_imu = PR.fit_modality_preprocessor(imu_pool_raw, pca_dim=16); del imu_pool_raw
    # Use inherited PB1B loader directly (same sampled-row convention as all prior stages).
    import pbr1b_worker as BW
    eval_imu = {"native": {}, "pca16": {}}
    for p in eval_ps:
        zi = BW.load_sampled_native(pre_imu, p, "inertial", None)
        eval_imu["native"][p] = zi
        eval_imu["pca16"][p] = C.E.B.transform_student_pca16(pre_imu, zi)
    pairs = [(a, b) for a in range(1, C.NUM_CLASSES) for b in range(a + 1, C.NUM_CLASSES)]
    participant_records = {}
    invariance_ok = True
    max_fg_diff_C = 0.0
    max_fg_diff_F = 0.0
    max_pair_shift_constancy_F = 0.0
    max_auc_diff_C = 0.0
    max_auc_diff_F = 0.0
    invariance_auc_checks = 0
    tie_pairs_checked_A = 0
    tie_pairs_checked_F = 0
    max_abs_logit_offset_check = 0.0
    # Synthetic tie-aware invariance test (constant class offsets preserve rank/ties)
    tie_scores_A = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    tie_y = np.array([True, False, True, False])
    tie_scores_F = tie_scores_A + 3.7
    tie_scores_C = tie_scores_A
    tie_test_ok = (C.tie_aware_auc(tie_scores_A, tie_y) == C.tie_aware_auc(tie_scores_C, tie_y) ==
                   C.tie_aware_auc(tie_scores_F, tie_y) == 0.5)
    total_valid_pairs_sum = 0
    total_possible_pairs = 0
    for cond in C.CONDITIONS:
        for trep in C.TEACHERS:
            for srep in C.STUDENTS:
                oc = orig_cells[(cond, trep, srep)]
                ec = corr_cells[(cond, trep, srep)]
                fidA = oc["fit_id"]; fidE = ec["fit_id"]
                WA = np.asarray(p1br_models[f"W__{fidA}"], dtype=np.float64)
                bA = np.asarray(p1br_models[f"b__{fidA}"], dtype=np.float64)
                WE = np.asarray(p1cr_models[f"W__{fidE}"], dtype=np.float64)
                bE = np.asarray(p1cr_models[f"b__{fidE}"], dtype=np.float64)
                c_meta = p1d_rot["offset_metadata"][f"{cond}|{trep}|{srep}|C"]
                f_meta = p1e_rot["offset_metadata"][f"{cond}|{trep}|{srep}|F"]
                deltaC = float(c_meta["offset_delta"])
                dF = np.asarray(f_meta["offset_vector"], dtype=np.float64)
                if dF.shape != (C.NUM_CLASSES,) or dF[18] != 0.0:
                    raise RuntimeError("bad stored F offset")
                for p in eval_ps:
                    zA = eval_imu[srep][p] @ WA.T + bA[None, :]
                    zE = eval_imu[srep][p] @ WE.T + bE[None, :]
                    zC = zA.copy(); zC[:, 0] += deltaC
                    zF = zA + dF[None, :]
                    # A vs C: class-0-only offset preserves foreground logits exactly.
                    # A vs F: full-class constant offsets shift raw pair scores by a
                    # pair-specific constant; rank order/ties/tie-aware AUROC invariant.
                    fgA = zA[:, 1:]; fgC = zC[:, 1:]; fgF = zF[:, 1:]
                    if not np.array_equal(fgA, fgC):
                        invariance_ok = False
                    max_fg_diff_C = max(max_fg_diff_C, float(np.max(np.abs(fgC - fgA))))
                    max_fg_diff_F = max(max_fg_diff_F, float(np.max(np.abs(fgF - fgA))))
                    pairA = fgA[:, :, None] - fgA[:, None, :]
                    pairC = fgC[:, :, None] - fgC[:, None, :]
                    if not np.array_equal(pairA, pairC):
                        invariance_ok = False
                    # offset application exact relative to expected addition
                    max_abs_logit_offset_check = max(
                        max_abs_logit_offset_check,
                        float(np.max(np.abs(zF - (zA + dF[None, :])))),
                        float(np.max(np.abs(zC - zA))),
                    )
                    y = labels_eval[p]
                    arm_aucs = {}
                    valid_mask = []
                    tie_pair_count_A = 0
                    tie_pair_count_F = 0
                    for a, b in pairs:
                        mask = (y == a) | (y == b)
                        pos = (y == a)
                        n_pos = int(np.sum(pos)); n_neg = int(np.sum(mask)) - n_pos
                        valid = bool(n_pos > 0 and n_neg > 0)
                        valid_mask.append(valid)
                        if not valid:
                            continue
                        scores = {arm: None for arm in C.ARMS_PAIRWISE}
                        scores["A"] = zA[mask, a] - zA[mask, b]
                        scores["C"] = zC[mask, a] - zC[mask, b]
                        scores["E"] = zE[mask, a] - zE[mask, b]
                        scores["F"] = zF[mask, a] - zF[mask, b]
                        if not np.array_equal(scores["A"], scores["C"]):
                            invariance_ok = False
                        if np.unique(scores["A"]).size < scores["A"].size:
                            tie_pair_count_A += 1
                        if np.unique(scores["F"]).size < scores["F"].size:
                            tie_pair_count_F += 1
                        shiftF = scores["F"] - scores["A"]
                        shift_err = float(np.ptp(shiftF))
                        max_pair_shift_constancy_F = max(max_pair_shift_constancy_F, shift_err)
                        if shift_err > 1e-12:
                            invariance_ok = False
                        pos_mask = pos[mask]
                        for arm in C.ARMS_PAIRWISE:
                            auc = C.tie_aware_auc(scores[arm], pos_mask)
                            arm_aucs.setdefault(arm, []).append((a, b, auc))
                            if arm in ("C", "F"):
                                invariance_auc_checks += 1
                    # Direct same-pair equality check for A/C/F incl ties
                    by_pair = {arm: {(a, b): auc for a, b, auc in arm_aucs.get(arm, [])} for arm in C.ARMS_PAIRWISE}
                    valid_pair_keys = list(by_pair["A"].keys())
                    for k in valid_pair_keys:
                        dc = abs(by_pair["C"][k] - by_pair["A"][k])
                        df = abs(by_pair["F"][k] - by_pair["A"][k])
                        max_auc_diff_C = max(max_auc_diff_C, dc)
                        max_auc_diff_F = max(max_auc_diff_F, df)
                        if dc > 1e-12 or df > 1e-12:
                            invariance_ok = False
                    tie_pairs_checked_A += tie_pair_count_A
                    tie_pairs_checked_F += tie_pair_count_F
                    p_rec = {
                        "condition_key": cond, "teacher_representation": trep,
                        "student_representation": srep, "participant": p,
                        "valid_pairs_count": int(sum(valid_mask)),
                        "valid_pair_fraction": float(sum(valid_mask) / len(pairs)),
                        "valid_mask": [bool(v) for v in valid_mask],
                        "pairs": [[a, b] for a, b in pairs],
                        "tie_pair_count_A": int(tie_pair_count_A),
                        "arms": {},
                    }
                    for arm in C.ARMS_PAIRWISE:
                        aucs = arm_aucs.get(arm, [])
                        vals = [float(auc) for _, _, auc in aucs]
                        p_rec["arms"][arm] = {
                            "pairwise_auc_mean": float(np.mean(vals)) if vals else None,
                            "pairwise_auc_by_pair": [None if not valid_mask[i] else None for i in range(len(pairs))],
                        }
                        # fill by pair in deterministic pair order
                        lookup = {(a, b): auc for a, b, auc in aucs}
                        p_rec["arms"][arm]["pairwise_auc_by_pair"] = [
                            (float(lookup[(a, b)]) if (a, b) in lookup else None) for a, b in pairs
                        ]
                    participant_records[f"{cond}|{trep}|{srep}|{p}"] = p_rec
                    total_valid_pairs_sum += int(sum(valid_mask))
                    total_possible_pairs += len(pairs)
    p1br_models.close(); p1cr_models.close()
    if not invariance_ok or max_fg_diff_C != 0.0 or max_fg_diff_F == 0.0 or not tie_test_ok:
        raise RuntimeError("A/C/F pairwise AUROC invariance failed")
    result = {
        "schema": "pbr2a-pairwise-rotation-v1",
        "rotation": int(rotation),
        "protocol_sha256": proto_sha,
        "numerical_environment": C.numerical_environment(),
        "roles": roles,
        "pairs": [[a, b] for a, b in pairs],
        "n_pairs": len(pairs),
        "participant_records": participant_records,
        "invariance": {
            "A_C_foreground_logits_exact": bool(max_fg_diff_C == 0.0),
            "A_C_pairwise_scores_exact": bool(max_fg_diff_C == 0.0),
            "A_F_foreground_logits_shift_constant_note": "F adds class-specific constants; foreground logits not equal, pairwise raw score shift constant per pair",
            "A_C_F_pairwise_auc_invariant_within_1e-12_including_ties": bool(invariance_ok and tie_test_ok),
            "synthetic_tie_aware_offset_invariance_passed": bool(tie_test_ok),
            "max_foreground_abs_diff_C": float(max_fg_diff_C),
            "max_foreground_abs_diff_F": float(max_fg_diff_F),
            "max_pairwise_shift_constancy_error_F": float(max_pair_shift_constancy_F),
            "max_abs_auc_diff_C": float(max_auc_diff_C),
            "max_abs_auc_diff_F": float(max_auc_diff_F),
            "auc_equality_checks": int(invariance_auc_checks),
            "tie_pairs_checked_A": int(tie_pairs_checked_A),
            "tie_pairs_checked_F": int(tie_pairs_checked_F),
            "max_abs_logit_offset_application_check": float(max_abs_logit_offset_check),
        },
        "coverage": {
            "n_participant_rotation_cells": len(participant_records),
            "sum_valid_pairs": int(total_valid_pairs_sum),
            "sum_possible_pairs": int(total_possible_pairs),
            "mean_valid_pair_fraction": float(total_valid_pairs_sum / total_possible_pairs),
        },
        "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                    "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024},
    }
    C.save_json_atomic(out_json, result)
    print(f"PBR2A_PAIRWISE_DONE rotation={rotation} records={len(participant_records)} "
          f"mean_valid_fraction={result['coverage']['mean_valid_pair_fraction']:.4f} "
          f"wall={result['runtime']['wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
