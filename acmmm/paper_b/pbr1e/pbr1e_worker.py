#!/usr/bin/env python3
"""PB-R1E per-rotation intercept-moment audit and full-class control F.

Reuses existing student/teacher maps and the PB-R1D A/C/E provenance.
No model training is performed; only 18 free additive class offsets are
solved on selected-anchor observations for F.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import resource
import sys
import time

import numpy as np

import pbr1e_common as C
import pbr1e_offsets as F
import pbr1d_offsets as DO
import pbr1d_worker as DW
import pbr1a_common as A
import pbr1a_preprocess as PR


def _softmax(Z):
    return C.B.softmax_np(Z)


def _mean_residual(p, q):
    return np.mean(p, axis=0) - np.mean(q, axis=0)


def _max_abs(x):
    return float(np.max(np.abs(np.asarray(x, dtype=np.float64))))


def _recursive_metrics_check(stored, recomputed, name=""):
    ok = True
    maxd = 0.0
    if isinstance(recomputed, dict):
        if not isinstance(stored, dict) or set(stored.keys()) != set(recomputed.keys()):
            return False, float("inf")
        for k in recomputed:
            o, d = _recursive_metrics_check(stored[k], recomputed[k], name + "/" + str(k))
            ok = ok and o
            maxd = max(maxd, d)
        return ok, maxd
    if isinstance(recomputed, (list, tuple, np.ndarray)):
        if not isinstance(stored, (list, tuple, np.ndarray)) or len(stored) != len(recomputed):
            return False, float("inf")
        for i, (sv, rv) in enumerate(zip(stored, recomputed)):
            o, d = _recursive_metrics_check(sv, rv, name + f"[{i}]")
            ok = ok and o
            maxd = max(maxd, d)
        return ok, maxd
    if isinstance(recomputed, (int, np.integer)) and not isinstance(recomputed, bool):
        try:
            return int(stored) == int(recomputed), 0.0
        except Exception:
            return False, float("inf")
    if isinstance(recomputed, bool):
        return bool(stored) == bool(recomputed), 0.0
    d = abs(float(stored) - float(recomputed))
    return bool(d <= C.TOL_ATOL + C.TOL_RTOL * abs(float(recomputed))), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    args = ap.parse_args()
    rotation = int(args.rotation)
    if rotation < 0 or rotation >= C.N_ROTATIONS:
        raise ValueError("invalid rotation")
    t_wall0 = time.perf_counter(); t_cpu0 = time.process_time()
    proto = C.verify_protocol()
    proto_sha = C.sha256_file(C.PROTOCOL_PATH)
    out_dir = os.path.join(C.PBR1E_PRIVATE, "rotations")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"rot{rotation}.json")
    if os.path.isfile(out_json):
        old = C.load_json(out_json)
        if old.get("protocol_sha256") == proto_sha and old.get("rotation") == rotation:
            print(f"PBR1E_SKIP rotation={rotation}", flush=True)
            return

    f_self = F.self_test_full_class_offsets()
    if not f_self["passed"]:
        raise RuntimeError(f"PB-R1E full-class offset self-test failed: {f_self}")
    d_self = DO.self_test_offsets()
    if not d_self["passed"]:
        raise RuntimeError("inherited PB-R1D offset self-test failed")
    m_self = C.D.PM.self_test_matching()
    if not m_self["passed"]:
        raise RuntimeError("inherited background matching self-test failed")

    roles = A.rotation_roles(rotation)
    anchors = roles["paired_anchor"]
    eval_ps = roles["eval"]
    manifests = {}
    for seed in C.SEEDS:
        m = C.B.load_manifest(rotation, seed)
        A.validate_manifest(m)
        if int(m["rotation"]) != rotation or int(m["seed"]) != seed:
            raise RuntimeError("manifest identity mismatch")
        manifests[seed] = m
    pbr1c_proto = C.load_json(C.PBR1C_PROTOCOL_PATH)
    all_shas = {}
    for rr in range(C.N_ROTATIONS):
        for seed in C.SEEDS:
            if rr == rotation:
                all_shas[f"rot{rr}_seed{seed}"] = manifests[seed]["manifest_sha256"]
            else:
                m = C.load_json(os.path.join(C.PBR1A_PRIVATE, "manifests", f"rot{rr}_seed{seed}.json"))
                all_shas[f"rot{rr}_seed{seed}"] = m["manifest_sha256"]
    if A.manifest_master_sha(all_shas) != pbr1c_proto["prerequisites"]["pbr1a_manifest_master_sha256"]:
        raise RuntimeError("manifest master hash mismatch")

    pbr1cr_rot_path = os.path.join(C.PBR1CR_PRIVATE, "rotations", f"rot{rotation}.json")
    pbr1cr_rot = C.load_json(pbr1cr_rot_path)
    if pbr1cr_rot.get("protocol_sha256") != C.PBR1CR_PROTOCOL_SHA or int(pbr1cr_rot["rotation"]) != rotation:
        raise RuntimeError("PB-R1C-R rotation metadata mismatch")
    pbr1d_rot_path = os.path.join(C.PBR1D_PRIVATE, "rotations", f"rot{rotation}.json")
    pbr1d_rot = C.load_json(pbr1d_rot_path)
    if pbr1d_rot.get("protocol_sha256") != C.PBR1D_PROTOCOL_SHA or int(pbr1d_rot["rotation"]) != rotation:
        raise RuntimeError("PB-R1D rotation metadata mismatch")
    r1d_cells = {}
    for cell in pbr1d_rot["cells"]:
        r1d_cells[(cell["condition_key"], cell["teacher_representation"],
                   cell["student_representation"], cell["arm"])] = cell
    r1d_offsets = pbr1d_rot["offset_metadata"]

    annotations = A.load_annotations()
    labels_by_p = {p: A.midpoint_labels(p, annotations) for p in C.PARTICIPANTS}
    labels_eval = {p: labels_by_p[p] for p in eval_ps}

    # PB-R1C teacher maps.
    ta_path = os.path.join(C.PBR1C_PRIVATE, "teachers", f"rot{rotation}.json")
    tm_path = os.path.join(C.PBR1C_PRIVATE, "teachers", f"rot{rotation}.npz")
    ta = C.load_json(ta_path)
    if ta.get("protocol_sha256") != C.PBR1C_PROTOCOL_SHA or int(ta["rotation"]) != rotation:
        raise RuntimeError("PB-R1C teacher metadata mismatch")
    tm = np.load(tm_path)
    teacher_maps = {}
    teacher_hashes = {}
    for rep in C.TEACHERS:
        Wt = np.asarray(tm[f"W__{rep}"], dtype=np.float64).copy()
        bt = np.asarray(tm[f"b__{rep}"], dtype=np.float64).copy()
        h = hashlib.sha256(Wt.tobytes() + bt.tobytes()).hexdigest()
        if h != ta["teachers"][rep]["map_sha256"] or h != pbr1cr_rot["pbr1c_teacher_map_hashes"][rep]:
            raise RuntimeError(f"PB-R1C teacher map hash mismatch: {rep}")
        teacher_maps[rep] = (Wt, bt)
        teacher_hashes[rep] = h
    tm.close()

    p1cr_models_path = os.path.join(C.PBR1CR_PRIVATE, "models", f"rot{rotation}.npz")
    p1cr_preds_path = os.path.join(C.PBR1CR_PRIVATE, "predictions", f"rot{rotation}.npz")
    p1br_models_path = os.path.join(C.PBR1BR_PRIVATE, "models", f"rot{rotation}.npz")
    p1br_preds_path = os.path.join(C.PBR1BR_PRIVATE, "predictions", f"rot{rotation}.npz")
    p1cr_models = np.load(p1cr_models_path)
    p1cr_preds = np.load(p1cr_preds_path)
    p1br_models = np.load(p1br_models_path)
    p1br_preds = np.load(p1br_preds_path)

    # Inherited unpaired-pool-only preprocessing, reproduced exactly.
    imu_pool_raw = []
    for p in roles["imu_only"]:
        raw = np.load(A.feature_path(p, "inertial"), allow_pickle=False)
        imu_pool_raw.append(np.asarray(raw[::2, :], dtype=np.float64)); del raw
    pre_imu = PR.fit_modality_preprocessor(imu_pool_raw, pca_dim=16); del imu_pool_raw
    vid_pool_raw = []
    for p in roles["video_labeled"]:
        raw = np.load(A.feature_path(p, "visual"), allow_pickle=False)
        vid_pool_raw.append(np.asarray(raw[::2, :], dtype=np.float64)); del raw
    pre_vid = PR.fit_modality_preprocessor(vid_pool_raw, pca_dim=32); del vid_pool_raw
    r1a_rot = C.load_json(os.path.join(C.PBR1A_PRIVATE, "rotations", f"rot{rotation}.json"))
    pre_parity = {}
    for mod, pre in (("inertial", pre_imu), ("visual", pre_vid)):
        st = r1a_rot["preprocessing"][mod]
        sv_ok = np.allclose(pre["singular_values"][:16], st["singular_values"],
                            atol=C.TOL_ATOL, rtol=C.TOL_RTOL)
        cs_ok = np.allclose(pre["component_scale"][:16], st["component_scale"],
                            atol=C.TOL_ATOL, rtol=C.TOL_RTOL)
        int_ok = (int(pre["n_train_rows"]) == int(st["n_train_rows"]) and
                  int(pre["active_dim"]) == int(st["active_dim"]) and
                  int(pre["valid_rank"]) == int(st["valid_rank"]))
        if not (sv_ok and cs_ok and int_ok):
            raise RuntimeError(f"preprocessing parity failure {mod}")
        pre_parity[mod] = {"singular_values_ok": bool(sv_ok),
                           "component_scale_ok": bool(cs_ok),
                           "integer_ok": bool(int_ok)}

    eval_imu = {"native": {}, "pca16": {}}
    for p in eval_ps:
        zi = C.B.load_sampled_native(pre_imu, p, "inertial", None)
        eval_imu["native"][p] = zi
        eval_imu["pca16"][p] = C.B.transform_student_pca16(pre_imu, zi)

    orig_cell_by_key = {}
    for cell in pbr1cr_rot["reused_original_cells"]:
        if cell.get("method") == C.ORIGINAL_METHOD and cell.get("teacher_variant", "original") == "original":
            orig_cell_by_key[(cell["condition_key"], cell["teacher_representation"],
                              cell["student_representation"])] = cell
    corr_cell_by_key = {}
    for cell in pbr1cr_rot["new_cells"]:
        if cell.get("method") == C.ORIGINAL_METHOD and cell.get("teacher_variant") == C.CORRECTED_VARIANT:
            corr_cell_by_key[(cell["condition_key"], cell["teacher_representation"],
                              cell["student_representation"])] = cell

    cells = []
    offset_metadata = {}
    teacher_delta_checks = {}
    moment_records = []
    cd_reconciliation = {}
    transitions = {}

    r1d_metric_checks = 0
    r1d_metric_ok = True
    r1d_metric_max_diff = 0.0
    r1d_offset_checks = 0
    r1d_offset_ok = True
    r1d_offset_max_diff = 0.0
    cd_target_max_diff = 0.0
    cd_delta_max_diff = 0.0
    cd_identity_consistency_max = 0.0
    moment_max_residual = 0.0
    moment_max_residual_original = 0.0
    moment_max_residual_corrected = 0.0
    f_failures = []
    f_max_residual = 0.0

    for cond in C.CONDITIONS:
        rows_by_p = C.B.manifest_rows(manifests[C.SEEDS[0]], cond)
        imu_anchor = {p: C.B.load_sampled_native(pre_imu, p, "inertial", rows_by_p[p]) for p in anchors}
        vid_anchor = {p: C.B.load_sampled_native(pre_vid, p, "visual", rows_by_p[p]) for p in anchors}
        teacher_logits_anchor = {}
        for rep in C.TEACHERS:
            Z = np.concatenate([C.B.transform_teacher_rep(pre_vid, vid_anchor[p], rep) for p in anchors], axis=0)
            Wt, bt = teacher_maps[rep]
            teacher_logits_anchor[rep] = Z @ Wt.T + bt[None, :]
        q_orig_teacher = {rep: _softmax(teacher_logits_anchor[rep]) for rep in C.TEACHERS}
        X_anchor = {
            "native": np.concatenate([imu_anchor[p] for p in anchors], axis=0),
            "pca16": np.concatenate([C.B.transform_student_pca16(pre_imu, imu_anchor[p]) for p in anchors], axis=0),
        }
        q_corr_teacher = {}
        teacher_delta = {}
        for trep in C.TEACHERS:
            meta = pbr1cr_rot["matching_metadata"].get(f"{cond}|{trep}")
            if meta is None:
                raise RuntimeError(f"missing PB-R1C-R matching metadata {cond}|{trep}")
            delta = float(meta["delta"])
            teacher_delta[trep] = delta
            zt = C.PM.adjust_background_logit(teacher_logits_anchor[trep], delta)
            q_corr = _softmax(zt)
            q_corr_teacher[trep] = q_corr
            ref_rep = meta["reference_teacher"]
            if ref_rep != C.REF_TEACHER[trep]:
                raise RuntimeError("reference teacher mismatch")
            ref_bg = float(np.mean(q_orig_teacher[ref_rep][:, 0]))
            adjusted_bg = float(np.mean(q_corr[:, 0]))
            residual_stored = abs(adjusted_bg - ref_bg)
            stored_adj_diff = abs(adjusted_bg - float(meta["adjusted_mean_bg_prob"]))
            target_diff = abs(ref_bg - float(meta["target_reference_mean_bg_prob"]))
            residual_diff = abs(residual_stored - float(meta["residual_abs"]))
            if (residual_stored > C.PROB_RESIDUAL_MAX or
                    stored_adj_diff > C.PROB_RESIDUAL_MAX or
                    target_diff > C.TOL_ATOL + C.TOL_RTOL * abs(ref_bg) or
                    residual_diff > C.PROB_RESIDUAL_MAX):
                raise RuntimeError(f"teacher delta/target parity failed {cond}|{trep}")
            teacher_delta_checks[f"{cond}|{trep}"] = {
                "source_teacher": trep, "reference_teacher": ref_rep,
                "stored_delta": delta, "recomputed_reference_mean_bg_prob": ref_bg,
                "stored_target_reference_mean_bg_prob": float(meta["target_reference_mean_bg_prob"]),
                "target_reference_abs_diff": target_diff,
                "stored_adjusted_mean_bg_prob": float(meta["adjusted_mean_bg_prob"]),
                "recomputed_adjusted_mean_bg_prob": adjusted_bg,
                "stored_adjusted_prob_abs_diff": stored_adj_diff,
                "recomputed_residual_abs": residual_stored,
                "stored_residual_abs_diff": residual_diff,
                "checks_passed": True,
            }

        eval_logits = {}
        for trep in C.TEACHERS:
            for srep in C.STUDENTS:
                oc = orig_cell_by_key.get((cond, trep, srep))
                ec = corr_cell_by_key.get((cond, trep, srep))
                if oc is None or ec is None:
                    raise RuntimeError(f"missing source cells {cond}|{trep}|{srep}")
                fidA = oc["fit_id"]; fidE = ec["fit_id"]
                WA = np.asarray(p1br_models[f"W__{fidA}"], dtype=np.float64)
                bA = np.asarray(p1br_models[f"b__{fidA}"], dtype=np.float64)
                WE = np.asarray(p1cr_models[f"W__{fidE}"], dtype=np.float64)
                bE = np.asarray(p1cr_models[f"b__{fidE}"], dtype=np.float64)
                WA_copy = WA.copy(); WE_copy = WE.copy()
                bA_copy = bA.copy(); bE_copy = bE.copy()
                wA_sha = hashlib.sha256(np.ascontiguousarray(WA).tobytes()).hexdigest()
                bA_sha = hashlib.sha256(np.ascontiguousarray(bA).tobytes()).hexdigest()

                zA = {}; zE = {}
                for p in eval_ps:
                    za = eval_imu[srep][p] @ WA.T + bA[None, :]
                    ze = eval_imu[srep][p] @ WE.T + bE[None, :]
                    zA[p] = za; zE[p] = ze
                    if not np.array_equal(np.argmax(za, axis=1).astype(np.int8),
                                          p1br_preds[f"{fidA}|{p}"]):
                        raise RuntimeError(f"PB-R1B-R prediction parity failed {cond}|{trep}|{srep}|{p}")
                    if not np.array_equal(np.argmax(ze, axis=1).astype(np.int8),
                                          p1cr_preds[f"{fidE}|{p}"]):
                        raise RuntimeError(f"PB-R1C-R prediction parity failed {cond}|{trep}|{srep}|{p}")
                zA_anchor = X_anchor[srep] @ WA.T + bA[None, :]
                zE_anchor = X_anchor[srep] @ WE.T + bE[None, :]
                pA_anchor = _softmax(zA_anchor)
                pE_anchor = _softmax(zE_anchor)
                n_anchor = int(zA_anchor.shape[0])

                # Task 1 moment identity for original and corrected fits.
                for variant, p_anchor, q_target in (
                    ("original", pA_anchor, q_orig_teacher[trep]),
                    ("corrected", pE_anchor, q_corr_teacher[trep]),
                ):
                    if q_target.shape[0] != p_anchor.shape[0]:
                        raise RuntimeError("anchor target/student row mismatch")
                    resid = _mean_residual(p_anchor, q_target)
                    maxabs = _max_abs(resid)
                    entry = {
                        "condition_key": cond,
                        "teacher_representation": trep,
                        "student_representation": srep,
                        "variant": variant,
                        "fit_id": fidA if variant == "original" else fidE,
                        "n_anchor_rows": n_anchor,
                        "target_mean_prob": [float(x) for x in np.mean(q_target, axis=0)],
                        "student_mean_prob": [float(x) for x in np.mean(p_anchor, axis=0)],
                        "residuals": [float(x) for x in resid],
                        "max_abs_residual": maxabs,
                    }
                    moment_records.append(entry)
                    moment_max_residual = max(moment_max_residual, maxabs)
                    if variant == "original":
                        moment_max_residual_original = max(moment_max_residual_original, maxabs)
                    else:
                        moment_max_residual_corrected = max(moment_max_residual_corrected, maxabs)
                resid_orig = _mean_residual(pA_anchor, q_orig_teacher[trep])
                resid_corr = _mean_residual(pE_anchor, q_corr_teacher[trep])

                # Task 2 F: freeze original W/b; solve only class offsets d.
                solF = F.solve_full_class_offsets(zA_anchor, q_corr_teacher[trep])
                if solF["n_anchor_rows"] != n_anchor:
                    raise RuntimeError("F anchor row count mismatch")
                dF = np.asarray(solF["offset_vector"], dtype=np.float64)
                zF = {}
                if solF["accepted"]:
                    for p in eval_ps:
                        zF[p] = F.apply_full_class_offsets(zA[p], dF)
                    f_max_residual = max(f_max_residual, float(solF["max_abs_residual"]))
                    feature_weight_unchanged = bool(
                        np.array_equal(WA, WA_copy) and np.array_equal(WE, WE_copy)
                        and np.array_equal(bA, bA_copy) and np.array_equal(bE, bE_copy))
                    if not feature_weight_unchanged:
                        raise RuntimeError("student weights changed during F")
                    diff_from_A_exact = all(
                        np.array_equal(zF[p], zA[p] + dF[None, :])
                        for p in eval_ps)
                    if not diff_from_A_exact:
                        raise RuntimeError("F logits are not A logits plus frozen offsets")
                    offset_metadata[f"{cond}|{trep}|{srep}|F"] = {
                        "condition_key": cond,
                        "teacher_representation": trep,
                        "student_representation": srep,
                        "control_arm": "F",
                        "arm_label": C.ARM_LABELS["F"],
                        "fit_data": "selected_anchor_IMU_only_with_corrected_teacher_targets",
                        "used_evaluation_observations_for_fit": False,
                        "used_target_labels": False,
                        "offset_vector": [float(x) for x in dF],
                        "offset_free_classes": [float(x) for x in dF[:18]],
                        "gauge_class": 18, "gauge_value": 0.0,
                        "n_anchor_rows": n_anchor,
                        "solver": solF,
                        "feature_weights_unchanged": bool(feature_weight_unchanged),
                        "W_original_sha256": wA_sha, "b_original_sha256": bA_sha,
                        "F_equals_A_plus_offset_exact": bool(diff_from_A_exact),
                        "target_definition": "corrected teacher selected-anchor full 19-class probabilities",
                    }
                else:
                    f_failures.append({
                        "condition_key": cond, "teacher_representation": trep,
                        "student_representation": srep, "status": solF["status"],
                        "max_abs_residual": float(solF["max_abs_residual"]),
                        "iterations": int(solF["iterations"]),
                    })
                    offset_metadata[f"{cond}|{trep}|{srep}|F"] = {
                        "condition_key": cond, "teacher_representation": trep,
                        "student_representation": srep, "control_arm": "F",
                        "arm_label": C.ARM_LABELS["F"],
                        "fit_data": "selected_anchor_IMU_only_with_corrected_teacher_targets",
                        "used_evaluation_observations_for_fit": False,
                        "used_target_labels": False,
                        "offset_vector": [float(x) for x in dF],
                        "n_anchor_rows": n_anchor, "solver": solF,
                        "feature_weights_unchanged": False if not np.array_equal(WA, WA_copy) else True,
                        "W_original_sha256": wA_sha, "b_original_sha256": bA_sha,
                        "F_equals_A_plus_offset_exact": False,
                        "target_definition": "corrected teacher selected-anchor full 19-class probabilities",
                    }

                # Reconstruct R1D C offset and reconcile C/D targets.
                target_C = float(np.mean(q_corr_teacher[trep][:, 0]))
                target_D = float(np.mean(pE_anchor[:, 0]))
                solC = DO.solve_background_offset(zA_anchor, target_C)
                solD = DO.solve_background_offset(zA_anchor, target_D)
                if solC["residual_abs"] > C.PROB_RESIDUAL_MAX or solD["residual_abs"] > C.PROB_RESIDUAL_MAX:
                    raise RuntimeError("C/D background offset residual failed")
                zC = {p: DO.apply_background_offset(zA[p], float(solC["delta"])) for p in eval_ps}

                omC_stored = r1d_offsets.get(f"{cond}|{trep}|{srep}|C")
                omD_stored = r1d_offsets.get(f"{cond}|{trep}|{srep}|D")
                if omC_stored is None or omD_stored is None:
                    raise RuntimeError("missing PB-R1D C/D offset metadata")
                diffC_stored = abs(float(solC["delta"]) - float(omC_stored["offset_delta"]))
                diffD_stored = abs(float(solD["delta"]) - float(omD_stored["offset_delta"]))
                diffC_target = abs(target_C - float(omC_stored["target_q"]))
                diffD_target = abs(target_D - float(omD_stored["target_q"]))
                r1d_offset_checks += 4
                r1d_offset_max_diff = max(r1d_offset_max_diff, diffC_stored, diffD_stored,
                                          diffC_target, diffD_target)
                if max(diffC_stored, diffD_stored, diffC_target, diffD_target) > C.TOL_ATOL + C.TOL_RTOL * max(
                        1.0, abs(target_C), abs(target_D)):
                    r1d_offset_ok = False
                target_diff = abs(target_C - target_D)
                delta_diff = abs(float(solC["delta"]) - float(solD["delta"]))
                identity_consistency = abs(target_diff - abs(float(resid_corr[0])))
                cd_target_max_diff = max(cd_target_max_diff, target_diff)
                cd_delta_max_diff = max(cd_delta_max_diff, delta_diff)
                cd_identity_consistency_max = max(cd_identity_consistency_max, identity_consistency)
                if identity_consistency > C.TOL_ATOL + C.TOL_RTOL * max(1.0, target_diff):
                    raise RuntimeError("C/D target vs corrected moment residual identity failed")
                cd_reconciliation[f"{cond}|{trep}|{srep}"] = {
                    "condition_key": cond, "teacher_representation": trep,
                    "student_representation": srep,
                    "target_C_corrected_teacher_anchor_mean_bg_prob": target_C,
                    "target_D_corrected_student_anchor_mean_bg_prob": target_D,
                    "target_abs_diff": target_diff,
                    "delta_C_recomputed": float(solC["delta"]),
                    "delta_D_recomputed": float(solD["delta"]),
                    "delta_abs_diff": delta_diff,
                    "stored_delta_C": float(omC_stored["offset_delta"]),
                    "stored_delta_D": float(omD_stored["offset_delta"]),
                    "recomputed_vs_stored_C_abs_diff": diffC_stored,
                    "recomputed_vs_stored_D_abs_diff": diffD_stored,
                    "stored_target_C_abs_diff": diffC_target,
                    "stored_target_D_abs_diff": diffD_target,
                    "original_moment_bg_residual": float(resid_orig[0]),
                    "corrected_moment_bg_residual": float(resid_corr[0]),
                    "target_C_minus_D_vs_abs_corrected_moment_bg_residual_abs_diff": identity_consistency,
                    "n_anchor_rows": n_anchor,
                }

                # Build A/C/E/F arm metrics and check R1D A/C/E parity.
                arm_eval_logits = {"A": zA, "C": zC, "E": zE}
                if solF["accepted"]:
                    arm_eval_logits["F"] = zF
                for arm in C.ARMS:
                    if arm == "F" and not solF["accepted"]:
                        continue
                    logits = arm_eval_logits[arm]
                    metrics_p = {p: DW.compute_arm_metrics(labels_eval[p], logits[p]) for p in eval_ps}
                    eval_logits[(trep, srep, arm)] = {p: logits[p] for p in eval_ps}
                    if arm in ("A", "C", "E"):
                        rcell = r1d_cells.get((cond, trep, srep, arm))
                        if rcell is None:
                            raise RuntimeError(f"missing PB-R1D cell for parity {cond}|{trep}|{srep}|{arm}")
                        for p in eval_ps:
                            ok, err = _recursive_metrics_check(
                                rcell["metrics_by_participant"][p], metrics_p[p],
                                f"pbr1e_r1d_parity_{cond}_{trep}_{srep}_{arm}_{p}")
                            r1d_metric_checks += 1
                            r1d_metric_max_diff = max(r1d_metric_max_diff, err)
                            if not ok:
                                r1d_metric_ok = False
                    cell_rec = {
                        "condition_key": cond,
                        "teacher_representation": trep,
                        "student_representation": srep,
                        "arm": arm,
                        "arm_label": C.ARM_LABELS[arm],
                        "fit_id_original": fidA,
                        "fit_id_corrected": fidE,
                        "control_offset": float(solC["delta"]) if arm == "C" else 0.0,
                        "f_full_class_offsets": [float(x) for x in dF] if arm == "F" else None,
                        "metrics_by_participant": metrics_p,
                    }
                    cells.append(cell_rec)

        # Pair transitions: target minus baseline (E-F, F-C, F-A).
        for trep in C.TEACHERS:
            for srep in C.STUDENTS:
                for target, baseline in C.PAIR_CONTRASTS:
                    key = f"{cond}|{trep}|{srep}|{target}_minus_{baseline}"
                    kt = (trep, srep, target); kb = (trep, srep, baseline)
                    if kt in eval_logits and kb in eval_logits:
                        transitions[key] = {
                            p: DW.compute_transition_metrics(labels_eval[p],
                                                             eval_logits[kb][p],
                                                             eval_logits[kt][p])
                            for p in eval_ps
                        }
        # Direct comparisons against original PCA16 teacher (A at pca16_standardized).
        for srep in C.STUDENTS:
            for target in ("E", "F"):
                key = f"{cond}|{srep}|{target}_native_minus_A_pca16_original"
                kt = ("native", srep, target); kb = ("pca16_standardized", srep, "A")
                if kt in eval_logits and kb in eval_logits:
                    transitions[key] = {
                        p: DW.compute_transition_metrics(labels_eval[p],
                                                         eval_logits[kb][p],
                                                         eval_logits[kt][p])
                        for p in eval_ps
                    }
        print(f"PBR1E_COND_DONE rotation={rotation} cond={cond} wall={time.perf_counter()-t_wall0:.1f}s", flush=True)

    if len(moment_records) != 32:
        raise RuntimeError(f"unexpected moment records {len(moment_records)}")
    if len(cd_reconciliation) != 16:
        raise RuntimeError(f"unexpected C/D reconciliation count {len(cd_reconciliation)}")
    if len(offset_metadata) != 16:
        raise RuntimeError(f"unexpected F offset metadata count {len(offset_metadata)}")
    if len(teacher_delta_checks) != 8:
        raise RuntimeError("unexpected teacher delta checks")
    expected_cells = 64 if not f_failures else 64 - len(f_failures)
    expected_trans = 64 if not f_failures else None
    if len(cells) != expected_cells:
        raise RuntimeError(f"unexpected cell count {len(cells)} expected {expected_cells}")
    if expected_trans is not None and len(transitions) != expected_trans:
        raise RuntimeError(f"unexpected transition count {len(transitions)}")
    if not (r1d_metric_ok and r1d_offset_ok):
        raise RuntimeError("PB-R1D A/C/E parity failed")

    elapsed_wall = time.perf_counter() - t_wall0
    elapsed_cpu = time.process_time() - t_cpu0
    result = {
        "schema": "pbr1e-rotation-result-v1",
        "rotation": int(rotation),
        "protocol_sha256": proto_sha,
        "numerical_environment": C.numerical_environment(),
        "roles": roles,
        "preprocessing_parity": pre_parity,
        "pbr1d_protocol_sha256": C.PBR1D_PROTOCOL_SHA,
        "pbr1cr_protocol_sha256": C.PBR1CR_PROTOCOL_SHA,
        "pbr1c_teacher_map_hashes": teacher_hashes,
        "pbr1cr_rotation_file_sha256": C.sha256_file(pbr1cr_rot_path),
        "pbr1d_rotation_file_sha256": C.sha256_file(pbr1d_rot_path),
        "pbr1cr_models_file_sha256": C.sha256_file(p1cr_models_path),
        "pbr1cr_predictions_file_sha256": C.sha256_file(p1cr_preds_path),
        "pbr1br_models_file_sha256": C.sha256_file(p1br_models_path),
        "pbr1br_predictions_file_sha256": C.sha256_file(p1br_preds_path),
        "full_class_offset_self_test": f_self,
        "background_offset_self_test": d_self,
        "matching_self_test": m_self,
        "teacher_delta_checks": teacher_delta_checks,
        "moment_identity_records": moment_records,
        "cd_reconciliation": cd_reconciliation,
        "offset_metadata": offset_metadata,
        "cells": cells,
        "foreground_transitions": transitions,
        "f_failures": f_failures,
        "moment_summary": {
            "max_abs_residual_all_fits_all_classes": float(moment_max_residual),
            "max_abs_residual_original_fits": float(moment_max_residual_original),
            "max_abs_residual_corrected_fits": float(moment_max_residual_corrected),
            "n_fit_records": len(moment_records),
        },
        "cd_summary": {
            "max_abs_target_C_minus_D": float(cd_target_max_diff),
            "max_abs_delta_C_minus_D": float(cd_delta_max_diff),
            "max_abs_target_diff_vs_abs_corrected_moment_bg_residual": float(cd_identity_consistency_max),
        },
        "f_summary": {
            "n_attempted": len(offset_metadata),
            "n_accepted": int(sum(1 for x in offset_metadata.values()
                                  if x["solver"]["accepted"])),
            "n_failed": len(f_failures),
            "max_abs_residual_all19": float(f_max_residual),
            "all_accepted": bool(len(f_failures) == 0),
        },
        "historical_parity": {
            "r1d_metric_checks": int(r1d_metric_checks),
            "r1d_metric_all_close": bool(r1d_metric_ok),
            "r1d_metric_max_abs_diff": float(r1d_metric_max_diff),
            "r1d_C_D_offset_and_target_checks": int(r1d_offset_checks),
            "r1d_C_D_offset_and_target_all_close": bool(r1d_offset_ok),
            "r1d_C_D_offset_and_target_max_abs_diff": float(r1d_offset_max_diff),
            "pb1br_prediction_parity": True,
            "pb1cr_prediction_parity": True,
        },
        "counts": {
            "n_cell_arms": len(cells),
            "n_per_cell_eval_participants": len(eval_ps),
            "n_arm_metric_records": sum(len(c["metrics_by_participant"]) for c in cells),
            "n_offset_metadata_entries": len(offset_metadata),
            "n_moment_identity_records": len(moment_records),
            "n_cd_reconciliation_entries": len(cd_reconciliation),
            "n_teacher_delta_checks": len(teacher_delta_checks),
            "n_foreground_transition_groups": len(transitions),
            "n_foreground_transition_participant_records": sum(len(v) for v in transitions.values()),
        },
        "runtime": {
            "wall_s": float(elapsed_wall), "cpu_s": float(elapsed_cpu),
            "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        },
    }
    C.save_json_atomic(out_json, result)
    print(f"PBR1E_ROT_DONE rotation={rotation} wall={elapsed_wall:.1f}s cpu={elapsed_cpu:.1f}s "
          f"cells={len(cells)} moment={len(moment_records)} f_offsets={len(offset_metadata)} "
          f"f_failures={len(f_failures)} transitions={len(transitions)}", flush=True)


if __name__ == "__main__":
    main()
