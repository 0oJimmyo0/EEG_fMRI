#!/usr/bin/env python3
"""PB-R1A per-rotation CPU scoring worker (one rotation per Slurm task).

Strict label separation:
- labeled video-only roles: labels used for teacher/supervised video only;
- unlabeled IMU-only roles: no labels read;
- paired anchors: labels never used by transfer/selection/preprocessing/tuning;
  anchor labels are read only by privileged supervised/matched-duration IMU and
  fusion references and by post-hoc selection coverage diagnostics;
- evaluation labels: read only inside metric computation after predictions;
- transfer functions receive features/teacher logits only, never labels.
Selected anchor video rows are read by row-indexed mmap access; unselected
anchor video rows are never materialized for budget conditions.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr1a_common as P
import pbr1a_preprocess as PR
import pbr1a_core as C

PROTOCOL_PATH = os.path.join(P.STAGE_PUBLIC, "CMJ_PBR1A_PROTOCOL_FROZEN.json")
PROTOCOL_SHA = "TO_BE_FROZEN"


def verify_protocol():
    if not os.path.isfile(PROTOCOL_PATH):
        raise FileNotFoundError("PB-R1A frozen protocol missing")
    h = P.sha256_file(PROTOCOL_PATH)
    if PROTOCOL_SHA != "TO_BE_FROZEN" and h != PROTOCOL_SHA:
        raise RuntimeError(f"PB-R1A protocol hash mismatch {h}")
    proto = P.load_json(PROTOCOL_PATH)
    if proto.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-R1A protocol not frozen")
    for rel, sha in proto.get("pinned_code_sha256", {}).items():
        path = os.path.join(P.REPO_ROOT, rel)
        if P.sha256_file(path) != sha:
            raise RuntimeError(f"pinned code hash mismatch for {rel}")
    return proto, h


def native_to_pca(pre, Z):
    Pmat = np.asarray(Z, dtype=np.float64) @ pre["components"]
    return (Pmat - pre["component_mean"][None, :]) / pre["component_scale"][None, :]


def load_sampled_native(pre, participant, modality, rows=None):
    path = P.feature_path(participant, modality)
    raw = np.load(path, allow_pickle=False, mmap_mode="r")
    T_s = P.sampled_T(participant)
    if rows is None:
        x = np.asarray(raw[::2, :], dtype=np.float64)
    else:
        rows = np.asarray(rows, dtype=np.int64)
        if rows.shape[0] == T_s and np.array_equal(rows, np.arange(T_s, dtype=np.int64)):
            x = np.asarray(raw[::2, :], dtype=np.float64)
        else:
            x = np.asarray(raw[2 * rows, :], dtype=np.float64)
    del raw
    if x.shape[0] != (T_s if rows is None else len(rows)):
        raise RuntimeError("sampled row count mismatch")
    return PR.transform_native(pre, x)


def combine_teacher_logits(model, Z):
    return np.asarray(Z, dtype=np.float64) @ model["W"].T + model["b"][None, :]


def feat_blocks_mean(arr, blocks, n_full_blocks):
    """Mean feature per selected 10-row block; for all_pair ignore incomplete tail."""
    blocks_sorted = sorted(int(b) for b in blocks)
    arr = np.asarray(arr, dtype=np.float64)
    use_n = len(blocks_sorted) * P.BLOCK_ROWS
    if use_n > arr.shape[0]:
        raise ValueError("selected block rows exceed feature rows")
    # Selected budget rows are exactly blocks_sorted x 10 contiguous rows in order.
    shape = (len(blocks_sorted), P.BLOCK_ROWS, arr.shape[1])
    return arr[:use_n].reshape(shape).mean(axis=1)


def mean_offdiag_cosine(block_mat):
    n = block_mat.shape[0]
    if n < 2:
        return 0.0
    norms = np.linalg.norm(block_mat, axis=1)
    unit = block_mat / np.maximum(norms[:, None], 1e-12)
    sim = unit @ unit.T
    total = float(np.sum(sim) - np.trace(sim))
    return float(total / (n * (n - 1)))


def compute_selection_diagnostics(manifest, condition_key, rows_by_p, labels_by_p, anchor_feat_native):
    anchors = manifest["anchor_participants"]
    cond = manifest["conditions"][condition_key]
    labs = np.concatenate([labels_by_p[p][rows_by_p[p]] for p in anchors])
    counts = np.bincount(labs, minlength=P.NUM_CLASSES).astype(np.int64)
    prob = counts.astype(np.float64) / max(int(counts.sum()), 1)
    nz = prob > 0
    entropy = float(-np.sum(prob[nz] * np.log(prob[nz]))) if np.any(nz) else 0.0
    class_redundancy = 1.0 - entropy / float(np.log(P.NUM_CLASSES))
    present = int(np.count_nonzero(counts))
    fg_present = int(np.count_nonzero(counts[1:]))
    # temporal block proximity (1 = all blocks at same/near time, 0 = maximally spread)
    prox_vals = []
    for p in anchors:
        blocks = sorted(int(b) for b in cond["selected_blocks"][p])
        n_full = int(manifest["per_anchor_orders"][p]["n_full_blocks"])
        if len(blocks) >= 2 and n_full > 1:
            vals = []
            for i in range(len(blocks)):
                for j in range(i + 1, len(blocks)):
                    vals.append(1.0 - (blocks[j] - blocks[i]) / float(n_full - 1))
            prox_vals.append(float(np.mean(vals)))
        else:
            prox_vals.append(0.0)
    temporal_redundancy = float(np.mean(prox_vals))
    feat_red = {"inertial": [], "visual": []}
    for mod in ("inertial", "visual"):
        for p in anchors:
            blocks = sorted(int(b) for b in cond["selected_blocks"][p])
            arr = anchor_feat_native[mod][p]
            bm = feat_blocks_mean(arr, blocks, manifest["per_anchor_orders"][p]["n_full_blocks"])
            feat_red[mod].append(mean_offdiag_cosine(bm))
    return {
        "schema": "pbr1a-selection-diagnostics-v1",
        "rotation": int(manifest["rotation"]),
        "seed": int(manifest["seed"]),
        "condition_key": condition_key,
        "manifest_sha256": manifest["manifest_sha256"],
        "actual_duration_s": int(cond["duration_s"]),
        "n_rows": int(cond["n_rows"]),
        "blocks_per_anchor": cond["blocks_per_anchor"],
        "per_anchor_blocks_rounding_invariant": bool(
            all(len(cond["selected_blocks"][p]) == cond["blocks_per_anchor"]
                for p in anchors) if cond["blocks_per_anchor"] is not None else True
        ),
        "class_counts_19": {str(i): int(counts[i]) for i in range(P.NUM_CLASSES)},
        "classes_present_19": present,
        "foreground_classes_present_18": fg_present,
        "class_coverage_19_fraction": float(present / P.NUM_CLASSES),
        "foreground_class_coverage_18_fraction": float(fg_present / P.ACTIVITY_CLASSES),
        "normalized_class_entropy": float(entropy / float(np.log(P.NUM_CLASSES))),
        "class_redundancy": float(class_redundancy),
        "effective_classes": float(np.exp(entropy)),
        "temporal_block_redundancy": temporal_redundancy,
        "feature_redundancy_imu_native": float(np.mean(feat_red["inertial"])),
        "feature_redundancy_video_native": float(np.mean(feat_red["visual"])),
        "note": "post-hoc only; labels/features never used for selection or tuning",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    args = ap.parse_args()
    rotation = int(args.rotation)
    if rotation < 0 or rotation >= P.N_ROTATIONS:
        raise ValueError("invalid rotation")

    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    proto, proto_sha = verify_protocol()
    os.makedirs(os.path.join(P.PRIVATE_ROOT, "rotations"), exist_ok=True)
    os.makedirs(os.path.join(P.PRIVATE_ROOT, "predictions"), exist_ok=True)
    os.makedirs(os.path.join(P.PRIVATE_ROOT, "models"), exist_ok=True)
    out_json = os.path.join(P.PRIVATE_ROOT, "rotations", f"rot{rotation}.json")
    out_npz = os.path.join(P.PRIVATE_ROOT, "predictions", f"rot{rotation}.npz")
    out_models = os.path.join(P.PRIVATE_ROOT, "models", f"rot{rotation}.npz")

    roles = P.rotation_roles(rotation)
    anchors = roles["paired_anchor"]
    eval_ps = roles["eval"]

    # Load manifests and verify master hash against frozen protocol.
    manifests = {}
    manifest_shas = {}
    for seed in P.SEEDS:
        mpath = os.path.join(P.PRIVATE_ROOT, "manifests", f"rot{rotation}_seed{seed}.json")
        m = P.load_json(mpath)
        P.validate_manifest(m)
        if m["rotation"] != rotation or m["seed"] != seed:
            raise RuntimeError("manifest identity mismatch")
        manifest_shas[f"rot{rotation}_seed{seed}"] = m["manifest_sha256"]
        manifests[seed] = m
    # master hash over all 17*5 manifests
    all_shas = {}
    for r in range(P.N_ROTATIONS):
        for seed in P.SEEDS:
            if r == rotation:
                all_shas[f"rot{r}_seed{seed}"] = manifests[seed]["manifest_sha256"]
            else:
                p = os.path.join(P.PRIVATE_ROOT, "manifests", f"rot{r}_seed{seed}.json")
                dd = P.load_json(p)
                all_shas[f"rot{r}_seed{seed}"] = dd["manifest_sha256"]
    master = P.manifest_master_sha(all_shas)
    if master != proto["audit_receipt"]["manifest_master_sha256"]:
        raise RuntimeError("manifest master hash mismatch")

    annotations = P.load_annotations()
    labels_by_p = {p: P.midpoint_labels(p, annotations) for p in P.PARTICIPANTS}
    labels_eval = {p: labels_by_p[p] for p in eval_ps}

    # Preprocessing fitted only on each modality's unpaired pool.
    t_pre0 = time.perf_counter()
    imu_pool_raw = []
    for p in roles["imu_only"]:
        raw = np.load(P.feature_path(p, "inertial"), allow_pickle=False)
        imu_pool_raw.append(np.asarray(raw[::2, :], dtype=np.float64))
        del raw
    pre_imu = PR.fit_modality_preprocessor(imu_pool_raw, pca_dim=16)
    imu_pool_nat = [PR.transform_native(pre_imu, x) for x in imu_pool_raw]
    imu_pool_pca = [native_to_pca(pre_imu, z) for z in imu_pool_nat]
    del imu_pool_raw

    video_pool_raw = []
    for p in roles["video_labeled"]:
        raw = np.load(P.feature_path(p, "visual"), allow_pickle=False)
        video_pool_raw.append(np.asarray(raw[::2, :], dtype=np.float64))
        del raw
    pre_video = PR.fit_modality_preprocessor(video_pool_raw, pca_dim=16)
    video_pool_nat = [PR.transform_native(pre_video, x) for x in video_pool_raw]
    video_pool_pca = [native_to_pca(pre_video, z) for z in video_pool_nat]
    del video_pool_raw

    # Historical predictive alignment operators from unpaired pools only.
    ops = {
        "native": {
            "inertial": C.fit_direct_operators(imu_pool_nat),
            "visual": C.fit_direct_operators(video_pool_nat),
        },
        "pca16": {
            "inertial": C.fit_direct_operators(imu_pool_pca),
            "visual": C.fit_direct_operators(video_pool_pca),
        },
    }

    # Teacher classifier: labeled video-only participants only.
    labels_video_train = np.concatenate([labels_by_p[p] for p in roles["video_labeled"]])
    teacher = {}
    for rep, pool_list in (("native", video_pool_nat), ("pca16", video_pool_pca)):
        Xv = np.concatenate(pool_list, axis=0)
        teacher[rep] = C.fit_logistic(Xv, labels_video_train)
    # majority class from labeled video-only source only
    majority_class = int(np.argmax(np.bincount(labels_video_train, minlength=P.NUM_CLASSES)))
    del imu_pool_nat, imu_pool_pca, video_pool_nat, video_pool_pca
    pre_s = time.perf_counter() - t_pre0

    # Evaluation features (all eval rows) for both representations.
    eval_feat = {"native": {"inertial": {}, "visual": {}}, "pca16": {"inertial": {}, "visual": {}}}
    for p in eval_ps:
        for mod, pre in (("inertial", pre_imu), ("visual", pre_video)):
            zn = load_sampled_native(pre, p, mod, None)
            eval_feat["native"][mod][p] = zn
            eval_feat["pca16"][mod][p] = native_to_pca(pre, zn)

    cells = []
    fit_metadata = {}
    pred_store = {}
    model_maps = {}
    sensitivity_records = []
    selection_diagnostics = {}
    equivalence_records = []

    def register_linear_model(fit_id, input_kind, W, b):
        W = np.asarray(W, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64).reshape(-1)
        if W.ndim != 2 or W.shape[0] != P.NUM_CLASSES or b.shape != (P.NUM_CLASSES,):
            raise ValueError("linear model map shape invalid")
        model_maps[fit_id] = {"input": input_kind, "W": W, "b": b}

    def store_cell(fit_id, method, rep, budget, strategy, seeds, selection_key,
                   logits_by_p, eval_indices_by_p=None):
        preds_by_p = {}
        metrics_by_p = {}
        for p in eval_ps:
            if eval_indices_by_p is not None:
                pred_all = np.full(P.sampled_T(p), -1, dtype=np.int64)
                lg = logits_by_p[p]
                pred = C.argmax_first(lg)
                pred_full = np.full(P.sampled_T(p), -1, dtype=np.int64)
                pred_full[eval_indices_by_p[p]] = pred
                if np.any(pred_full < 0):
                    raise RuntimeError("partial prediction mask missing")
                preds = pred_full
            else:
                preds = C.argmax_first(logits_by_p[p])
            preds_by_p[p] = preds.astype(np.int8)
            pred_store[f"{fit_id}|{p}"] = preds_by_p[p]
            metrics_by_p[p] = C.compute_metrics(labels_eval[p], preds)
        cells.append({
            "method": method,
            "representation": rep,
            "budget": budget,
            "strategy": strategy,
            "seeds": [int(s) for s in seeds],
            "selection_key": selection_key,
            "fit_id": fit_id,
            "metrics_by_participant": metrics_by_p,
        })

    # Supervised video reference (privileged video at eval) and majority.
    for rep in P.REPRESENTATIONS:
        fit_id = f"supervised_video_{rep}"
        logits = {p: C.predict_logits(teacher[rep], eval_feat[rep]["visual"][p]) for p in eval_ps}
        fit_metadata[fit_id] = {
            "method": "supervised_video", "representation": rep,
            "model": "multinomial_logistic_C1_balanced",
            "n_iter": teacher[rep]["n_iter"], "converged": teacher[rep]["converged"],
            "classes": teacher[rep]["classes"], "coef_norm": teacher[rep]["coef_norm"],
            "linear_input": "video",
        }
        register_linear_model(fit_id, "video", teacher[rep]["W"], teacher[rep]["b"])
        store_cell(fit_id, "supervised_video", rep, "all", "all", P.SEEDS, "all_pair", logits)
        majority_logits = {p: np.ones((P.sampled_T(p), P.NUM_CLASSES), dtype=np.float64) * -5.0 for p in eval_ps}
        for p in eval_ps:
            majority_logits[p][:, majority_class] = 5.0
        fid = f"majority_{rep}"
        maj_b = np.full(P.NUM_CLASSES, -5.0, dtype=np.float64)
        maj_b[majority_class] = 5.0
        fit_metadata[fid] = {"method": "majority", "representation": rep,
                             "majority_class": majority_class, "linear_input": "constant"}
        register_linear_model(fid, "constant", np.zeros((P.NUM_CLASSES, 1), dtype=np.float64), maj_b)
        store_cell(fid, "majority", rep, "all", "all", P.SEEDS, "all_pair", majority_logits)

    # Build selection tasks: all_pair + deterministic contiguous/uniform + seeded random.
    tasks = [("all_pair", "all_pair", "all", "all", P.SEEDS[0], P.SEEDS, "all_pair")]
    for budget in P.BUDGET_ORDER:
        for strategy in ("contiguous", "uniform"):
            tasks.append((f"{budget}_{strategy}", f"{budget}_{strategy}", budget, strategy,
                          P.SEEDS[0], P.SEEDS, f"{budget}_{strategy}"))
        for seed in P.SEEDS:
            tasks.append((f"{budget}_random_seed{seed}", f"{budget}_random", budget, "random",
                          seed, [seed], f"{budget}_random_seed{seed}"))

    for task_idx, (sel_diag_key, cond_label, budget, strategy, manifest_seed, seed_values, sel_key) in enumerate(tasks):
        m = manifests[manifest_seed]
        cond_key = "all_pair" if budget == "all" else f"{budget}_{strategy}"
        rows_by_p = P.manifest_selected_rows(m, cond_key)
        # Load only selected rows for this task; transform native then derive PCA16.
        feat = {"native": {"inertial": {}, "visual": {}}, "pca16": {"inertial": {}, "visual": {}}}
        labels_anchor_sel = {}
        for p in anchors:
            rows = rows_by_p[p]
            labels_anchor_sel[p] = labels_by_p[p][rows]
            for mod, pre in (("inertial", pre_imu), ("visual", pre_video)):
                zn = load_sampled_native(pre, p, mod, rows)
                feat["native"][mod][p] = zn
                feat["pca16"][mod][p] = native_to_pca(pre, zn)

        if sel_diag_key not in selection_diagnostics:
            selection_diagnostics[sel_diag_key] = compute_selection_diagnostics(
                m, cond_key, rows_by_p, labels_by_p, feat["native"]
            )
            selection_diagnostics[sel_diag_key]["selection_key"] = sel_diag_key
            selection_diagnostics[sel_diag_key]["strategy"] = strategy
            selection_diagnostics[sel_diag_key]["budget"] = budget
            selection_diagnostics[sel_diag_key]["manifest_seeds"] = seed_values

        labels_anchor_concat = np.concatenate([labels_anchor_sel[p] for p in anchors])

        for rep in P.REPRESENTATIONS:
            X_imu = np.concatenate([feat[rep]["inertial"][p] for p in anchors], axis=0)
            Y_vid = np.concatenate([feat[rep]["visual"][p] for p in anchors], axis=0)
            n_rows = int(X_imu.shape[0])
            Tl = combine_teacher_logits(teacher[rep], Y_vid)
            Psoft = C.softmax_np(Tl)
            eval_imu = {p: eval_feat[rep]["inertial"][p] for p in eval_ps}
            eval_vid = {p: eval_feat[rep]["visual"][p] for p in eval_ps}

            def record_ridge_sensitivity(fit, fit_id):
                for alpha in fit["alphas"]:
                    M_a, bias_a = C.ridge_composite_map(fit, teacher[rep]["W"], teacher[rep]["b"], alpha=alpha)
                    m_by_p = {}
                    for p in eval_ps:
                        lg = (eval_imu[p] - fit["mx"][None, :]) @ M_a + bias_a[None, :]
                        preds = C.argmax_first(lg)
                        m_by_p[p] = float(C.compute_metrics(labels_eval[p], preds)["macro_f1"])
                    sensitivity_records.append({
                        "rotation": int(rotation),
                        "budget": budget,
                        "strategy": strategy,
                        "representation": rep,
                        "fit_id": fit_id,
                        "seeds": [int(s) for s in seed_values],
                        "selection_key": sel_key,
                        "alpha": float(alpha),
                        "gcv": float(fit["gcv"][str(alpha)]),
                        "macro_f1_by_participant": m_by_p,
                    })

            # Primary LightAlign-style ridge at every selection task.
            ridge_fit = C.fit_ridge_gcv(X_imu, Y_vid)
            rid = f"lightalign_ridge_{sel_diag_key}_{rep}"
            M_r, bias_r = C.ridge_composite_map(
                ridge_fit, teacher[rep]["W"], teacher[rep]["b"], alpha=ridge_fit["alpha"]
            )
            logits_ridge = {
                p: (eval_imu[p] - ridge_fit["mx"][None, :]) @ M_r + bias_r[None, :] for p in eval_ps
            }
            fit_metadata[rid] = {
                "method": "lightalign_ridge", "representation": rep,
                "alpha": float(ridge_fit["alpha"]),
                "alpha_grid": ridge_fit["alphas"],
                "gcv": ridge_fit["gcv"],
                "n_rows": int(ridge_fit["n_rows"]), "n_targets": int(ridge_fit["n_targets"]),
                "n_features": int(X_imu.shape[1]),
                "linear_input": "imu",
            }
            register_linear_model(
                rid, "imu", M_r.T,
                bias_r - ridge_fit["mx"] @ M_r,
            )
            store_cell(rid, "lightalign_ridge", rep, budget, strategy, seed_values, sel_key, logits_ridge)
            record_ridge_sensitivity(ridge_fit, rid)

            # Matched-duration labeled IMU reference (privileged labels) for every task.
            if budget == "all":
                # identical to full supervised IMU on all anchor rows; fitted below once
                pass
            else:
                mid = f"matched_labeled_imu_{sel_diag_key}_{rep}"
                m_imu = C.fit_logistic(X_imu, labels_anchor_concat)
                fit_metadata[mid] = {
                    "method": "matched_labeled_imu", "representation": rep,
                    "n_rows": int(n_rows), "n_iter": m_imu["n_iter"],
                    "converged": m_imu["converged"], "classes": m_imu["classes"],
                    "coef_norm": m_imu["coef_norm"], "linear_input": "imu",
                }
                register_linear_model(mid, "imu", m_imu["W"], m_imu["b"])
                logits_m = {p: C.predict_logits(m_imu, eval_imu[p]) for p in eval_ps}
                store_cell(mid, "matched_labeled_imu", rep, budget, strategy, seed_values, sel_key, logits_m)

            if budget == "all":
                # Supervised IMU and fusion references use all labeled anchor rows.
                sup_imu = C.fit_logistic(X_imu, labels_anchor_concat)
                sid = f"supervised_imu_{rep}"
                fit_metadata[sid] = {
                    "method": "supervised_imu", "representation": rep,
                    "n_rows": int(n_rows), "n_iter": sup_imu["n_iter"],
                    "converged": sup_imu["converged"], "classes": sup_imu["classes"],
                    "coef_norm": sup_imu["coef_norm"], "linear_input": "imu",
                }
                register_linear_model(sid, "imu", sup_imu["W"], sup_imu["b"])
                logits_si = {p: C.predict_logits(sup_imu, eval_imu[p]) for p in eval_ps}
                store_cell(sid, "supervised_imu", rep, "all", "all", P.SEEDS, "all_pair", logits_si)
                # all-pair matched-duration reference is the same model/predictions
                cells.append({
                    "method": "matched_labeled_imu", "representation": rep,
                    "budget": "all", "strategy": "all", "seeds": [int(s) for s in P.SEEDS],
                    "selection_key": sel_key, "fit_id": sid,
                    "metrics_by_participant": {p: C.compute_metrics(labels_eval[p], C.argmax_first(logits_si[p])) for p in eval_ps},
                })
                for p in eval_ps:
                    pred_store[f"{sid}|{p}"] = C.argmax_first(logits_si[p]).astype(np.int8)

                X_fusion = np.concatenate([X_imu, Y_vid], axis=1)
                sup_fus = C.fit_logistic(X_fusion, labels_anchor_concat)
                fid = f"supervised_fusion_{rep}"
                fit_metadata[fid] = {
                    "method": "supervised_fusion", "representation": rep,
                    "n_rows": int(n_rows), "n_iter": sup_fus["n_iter"],
                    "converged": sup_fus["converged"], "classes": sup_fus["classes"],
                    "coef_norm": sup_fus["coef_norm"], "linear_input": "fusion",
                }
                register_linear_model(fid, "fusion", sup_fus["W"], sup_fus["b"])
                eval_fus = {p: np.concatenate([eval_imu[p], eval_vid[p]], axis=1) for p in eval_ps}
                logits_fus = {p: C.predict_logits(sup_fus, eval_fus[p]) for p in eval_ps}
                store_cell(fid, "supervised_fusion", rep, "all", "all", P.SEEDS, "all_pair", logits_fus)

                # Direct teacher-logit ridge; matched-alpha equivalence check.
                direct_fit = C.fit_ridge_gcv(X_imu, Tl)
                did = f"direct_logit_ridge_all_pair_{rep}"
                fit_metadata[did] = {
                    "method": "direct_logit_ridge", "representation": rep,
                    "alpha": float(direct_fit["alpha"]), "alpha_grid": direct_fit["alphas"],
                    "gcv": direct_fit["gcv"], "n_rows": int(direct_fit["n_rows"]),
                    "n_targets": int(direct_fit["n_targets"]),
                    "n_features": int(X_imu.shape[1]), "linear_input": "imu",
                }
                B_dir, mx_dir, my_dir = C.ridge_map_at_alpha(direct_fit)
                register_linear_model(did, "imu", B_dir.T, my_dir - mx_dir @ B_dir)
                logits_dir = {p: C.direct_logit_ridge_logits(direct_fit, eval_imu[p]) for p in eval_ps}
                store_cell(did, "direct_logit_ridge", rep, "all", "all", P.SEEDS, "all_pair", logits_dir)
                # equivalence under matched alpha/centering (composed map vs direct map)
                max_abs = 0.0
                pred_equal = True
                for p in eval_ps:
                    l1 = logits_ridge[p]
                    l2 = C.direct_logit_ridge_logits(direct_fit, eval_imu[p], alpha=ridge_fit["alpha"])
                    max_abs = max(max_abs, float(np.max(np.abs(l1 - l2))))
                    pred_equal = pred_equal and bool(np.array_equal(C.argmax_first(l1), C.argmax_first(l2)))
                equivalence_records.append({
                    "rotation": int(rotation), "representation": rep,
                    "condition": "all_pair", "alpha_matched": float(ridge_fit["alpha"]),
                    "max_abs_logit_diff": max_abs, "predictions_equal": pred_equal,
                    "pass_atol_1e-8": bool(max_abs <= 1e-8 and pred_equal),
                })

                # Procrustes
                proc_fit = C.fit_procrustes(X_imu, Y_vid)
                pid = f"procrustes_all_pair_{rep}"
                fit_metadata[pid] = {
                    "method": "procrustes", "representation": rep,
                    "n_rows": int(proc_fit["n_rows"]),
                    "singular_values": proc_fit["singular_values"].tolist(),
                    "orthogonality_error": proc_fit["orthogonality_error"],
                    "linear_input": "imu",
                }
                M_proc = proc_fit["Q"] @ teacher[rep]["W"].T
                bias_proc = proc_fit["my"] @ teacher[rep]["W"].T + teacher[rep]["b"]
                register_linear_model(pid, "imu", M_proc.T, bias_proc - proc_fit["mx"] @ M_proc)
                logits_proc = {p: C.procrustes_logits_via_teacher(
                    proc_fit, eval_imu[p], teacher[rep]["W"], teacher[rep]["b"]
                ) for p in eval_ps}
                store_cell(pid, "procrustes", rep, "all", "all", P.SEEDS, "all_pair", logits_proc)

                # Soft-label distillation
                sd_fit = C.fit_soft_distillation(X_imu, Psoft)
                sd_id = f"soft_distill_all_pair_{rep}"
                fit_metadata[sd_id] = {
                    "method": "soft_distill", "representation": rep,
                    "C": sd_fit["C"], "success": sd_fit["success"], "status": sd_fit["status"],
                    "message": sd_fit["message"], "nit": sd_fit["nit"], "fun": sd_fit["fun"],
                    "grad_inf_norm": sd_fit["grad_inf_norm"], "function_calls": sd_fit["function_calls"],
                    "n_rows": int(n_rows), "linear_input": "imu",
                }
                register_linear_model(sd_id, "imu", sd_fit["W"].T, sd_fit["b"])
                logits_sd = {p: C.predict_soft_distill(sd_fit, eval_imu[p]) for p in eval_ps}
                store_cell(sd_id, "soft_distill", rep, "all", "all", P.SEEDS, "all_pair", logits_sd)

                # Historical predictive alignment
                hid = f"historical_alignment_all_pair_{rep}"
                if rep == "pca16":
                    hist_fit = C.historical_solve_dense_pca16(
                        ops[rep]["inertial"], ops[rep]["visual"],
                        X_imu.T.copy(), Y_vid.T.copy(),
                    )
                else:
                    hist_fit = C.historical_solve_native_pcg(
                        ops[rep]["inertial"], ops[rep]["visual"],
                        X_imu.T.copy(), Y_vid.T.copy(),
                    )
                fit_metadata[hid] = {
                    "method": "historical_alignment", "representation": rep,
                    "solver": hist_fit["solver"], "converged": hist_fit["converged"],
                    "iterations": hist_fit["iterations"],
                    "relative_residual": hist_fit["relative_residual"],
                    "objective_terms": hist_fit["objective_terms"],
                    "n_rows": int(n_rows),
                    "requested_rtol": hist_fit.get("requested_rtol"),
                    "maxiter": hist_fit.get("maxiter"),
                    "linear_input": "imu",
                }
                # W maps IMU(dx) -> video(dy); composite logits = X @ (Wt @ W)^T + bt
                M_hist = teacher[rep]["W"] @ hist_fit["W"]  # 19 x dx
                register_linear_model(hid, "imu", M_hist, teacher[rep]["b"])
                logits_hist = {p: eval_imu[p] @ M_hist.T + teacher[rep]["b"][None, :] for p in eval_ps}
                store_cell(hid, "historical_alignment", rep, "all", "all", P.SEEDS, "all_pair", logits_hist)

                # Shuffled-pair controls for all five transfer methods
                for seed in P.SEEDS:
                    perm = P.rng_for([P.SHUFFLE_RNG_BASE, int(seed), int(rotation)]).permutation(n_rows)
                    Y_shuf = Y_vid[perm]
                    Tl_shuf = Tl[perm]
                    P_shuf = Psoft[perm]
                    # primary ridge shuffled
                    rs_fit = C.fit_ridge_gcv(X_imu, Y_shuf)
                    rfid = f"lightalign_ridge_shuffled_all_pair_{rep}_s{seed}"
                    fit_metadata[rfid] = {
                        "method": "lightalign_ridge_shuffled", "representation": rep,
                        "alpha": float(rs_fit["alpha"]), "gcv": rs_fit["gcv"],
                        "n_rows": int(rs_fit["n_rows"]), "shuffle_seed": int(seed),
                        "RNG_key": [P.SHUFFLE_RNG_BASE, int(seed), int(rotation)],
                        "linear_input": "imu",
                    }
                    M_rs, bias_rs = C.ridge_composite_map(
                        rs_fit, teacher[rep]["W"], teacher[rep]["b"], alpha=rs_fit["alpha"]
                    )
                    register_linear_model(rfid, "imu", M_rs.T, bias_rs - rs_fit["mx"] @ M_rs)
                    logits_rs = {
                        p: (eval_imu[p] - rs_fit["mx"][None, :]) @ M_rs + bias_rs[None, :]
                        for p in eval_ps
                    }
                    store_cell(rfid, "lightalign_ridge_shuffled", rep, "all", "all", [seed], "all_pair", logits_rs)
                    # direct logit ridge shuffled
                    dfs_fit = C.fit_ridge_gcv(X_imu, Tl_shuf)
                    dfid = f"direct_logit_ridge_shuffled_all_pair_{rep}_s{seed}"
                    fit_metadata[dfid] = {
                        "method": "direct_logit_ridge_shuffled", "representation": rep,
                        "alpha": float(dfs_fit["alpha"]), "gcv": dfs_fit["gcv"],
                        "n_rows": int(dfs_fit["n_rows"]), "shuffle_seed": int(seed),
                        "linear_input": "imu",
                    }
                    B_dfs, mx_dfs, my_dfs = C.ridge_map_at_alpha(dfs_fit)
                    register_linear_model(dfid, "imu", B_dfs.T, my_dfs - mx_dfs @ B_dfs)
                    logits_dfs = {p: C.direct_logit_ridge_logits(dfs_fit, eval_imu[p]) for p in eval_ps}
                    store_cell(dfid, "direct_logit_ridge_shuffled", rep, "all", "all", [seed], "all_pair", logits_dfs)
                    # procrustes shuffled
                    ps_fit = C.fit_procrustes(X_imu, Y_shuf)
                    pfid = f"procrustes_shuffled_all_pair_{rep}_s{seed}"
                    fit_metadata[pfid] = {
                        "method": "procrustes_shuffled", "representation": rep,
                        "n_rows": int(ps_fit["n_rows"]),
                        "orthogonality_error": ps_fit["orthogonality_error"],
                        "shuffle_seed": int(seed), "linear_input": "imu",
                    }
                    M_ps = ps_fit["Q"] @ teacher[rep]["W"].T
                    bias_ps = ps_fit["my"] @ teacher[rep]["W"].T + teacher[rep]["b"]
                    register_linear_model(pfid, "imu", M_ps.T, bias_ps - ps_fit["mx"] @ M_ps)
                    logits_ps = {p: C.procrustes_logits_via_teacher(
                        ps_fit, eval_imu[p], teacher[rep]["W"], teacher[rep]["b"]
                    ) for p in eval_ps}
                    store_cell(pfid, "procrustes_shuffled", rep, "all", "all", [seed], "all_pair", logits_ps)
                    # soft distillation shuffled
                    sds_fit = C.fit_soft_distillation(X_imu, P_shuf)
                    sfid = f"soft_distill_shuffled_all_pair_{rep}_s{seed}"
                    fit_metadata[sfid] = {
                        "method": "soft_distill_shuffled", "representation": rep,
                        "success": sds_fit["success"], "nit": sds_fit["nit"], "fun": sds_fit["fun"],
                        "grad_inf_norm": sds_fit["grad_inf_norm"], "shuffle_seed": int(seed),
                        "linear_input": "imu",
                    }
                    register_linear_model(sfid, "imu", sds_fit["W"].T, sds_fit["b"])
                    logits_sds = {p: C.predict_soft_distill(sds_fit, eval_imu[p]) for p in eval_ps}
                    store_cell(sfid, "soft_distill_shuffled", rep, "all", "all", [seed], "all_pair", logits_sds)
                    # historical shuffled
                    hfid = f"historical_alignment_shuffled_all_pair_{rep}_s{seed}"
                    if rep == "pca16":
                        hs_fit = C.historical_solve_dense_pca16(
                            ops[rep]["inertial"], ops[rep]["visual"],
                            X_imu.T.copy(), Y_shuf.T.copy(),
                        )
                    else:
                        hs_fit = C.historical_solve_native_pcg(
                            ops[rep]["inertial"], ops[rep]["visual"],
                            X_imu.T.copy(), Y_shuf.T.copy(),
                        )
                    fit_metadata[hfid] = {
                        "method": "historical_alignment_shuffled", "representation": rep,
                        "solver": hs_fit["solver"], "converged": hs_fit["converged"],
                        "iterations": hs_fit["iterations"],
                        "relative_residual": hs_fit["relative_residual"],
                        "objective_terms": hs_fit["objective_terms"],
                        "shuffle_seed": int(seed), "n_rows": int(n_rows),
                        "linear_input": "imu",
                    }
                    M_hs = teacher[rep]["W"] @ hs_fit["W"]
                    register_linear_model(hfid, "imu", M_hs, teacher[rep]["b"])
                    logits_hs = {p: eval_imu[p] @ M_hs.T + teacher[rep]["b"][None, :] for p in eval_ps}
                    store_cell(hfid, "historical_alignment_shuffled", rep, "all", "all", [seed], "all_pair", logits_hs)

            elif budget == "3m":
                # Other transfer baselines at 3-minute budgets (all strategies).
                df = C.fit_ridge_gcv(X_imu, Tl)
                dfid = f"direct_logit_ridge_{sel_diag_key}_{rep}"
                fit_metadata[dfid] = {
                    "method": "direct_logit_ridge", "representation": rep,
                    "alpha": float(df["alpha"]), "gcv": df["gcv"],
                    "n_rows": int(df["n_rows"]), "n_targets": int(df["n_targets"]),
                    "linear_input": "imu",
                }
                B_d, mx_d, my_d = C.ridge_map_at_alpha(df)
                register_linear_model(dfid, "imu", B_d.T, my_d - mx_d @ B_d)
                logits_d = {p: C.direct_logit_ridge_logits(df, eval_imu[p]) for p in eval_ps}
                store_cell(dfid, "direct_logit_ridge", rep, budget, strategy, seed_values, sel_key, logits_d)
                pf = C.fit_procrustes(X_imu, Y_vid)
                pfid = f"procrustes_{sel_diag_key}_{rep}"
                fit_metadata[pfid] = {
                    "method": "procrustes", "representation": rep,
                    "n_rows": int(pf["n_rows"]), "orthogonality_error": pf["orthogonality_error"],
                    "linear_input": "imu",
                }
                M_p = pf["Q"] @ teacher[rep]["W"].T
                bias_p = pf["my"] @ teacher[rep]["W"].T + teacher[rep]["b"]
                register_linear_model(pfid, "imu", M_p.T, bias_p - pf["mx"] @ M_p)
                logits_p = {p: C.procrustes_logits_via_teacher(
                    pf, eval_imu[p], teacher[rep]["W"], teacher[rep]["b"]
                ) for p in eval_ps}
                store_cell(pfid, "procrustes", rep, budget, strategy, seed_values, sel_key, logits_p)
                sdf = C.fit_soft_distillation(X_imu, Psoft)
                sfid = f"soft_distill_{sel_diag_key}_{rep}"
                fit_metadata[sfid] = {
                    "method": "soft_distill", "representation": rep,
                    "success": sdf["success"], "nit": sdf["nit"], "fun": sdf["fun"],
                    "grad_inf_norm": sdf["grad_inf_norm"], "n_rows": int(n_rows),
                    "linear_input": "imu",
                }
                register_linear_model(sfid, "imu", sdf["W"].T, sdf["b"])
                logits_s = {p: C.predict_soft_distill(sdf, eval_imu[p]) for p in eval_ps}
                store_cell(sfid, "soft_distill", rep, budget, strategy, seed_values, sel_key, logits_s)
                hfid = f"historical_alignment_{sel_diag_key}_{rep}"
                if rep == "pca16":
                    hf = C.historical_solve_dense_pca16(
                        ops[rep]["inertial"], ops[rep]["visual"],
                        X_imu.T.copy(), Y_vid.T.copy(),
                    )
                else:
                    hf = C.historical_solve_native_pcg(
                        ops[rep]["inertial"], ops[rep]["visual"],
                        X_imu.T.copy(), Y_vid.T.copy(),
                    )
                fit_metadata[hfid] = {
                    "method": "historical_alignment", "representation": rep,
                    "solver": hf["solver"], "converged": hf["converged"],
                    "iterations": hf["iterations"], "relative_residual": hf["relative_residual"],
                    "objective_terms": hf["objective_terms"], "n_rows": int(n_rows),
                    "linear_input": "imu",
                }
                M_h = teacher[rep]["W"] @ hf["W"]
                register_linear_model(hfid, "imu", M_h, teacher[rep]["b"])
                logits_h = {p: eval_imu[p] @ M_h.T + teacher[rep]["b"][None, :] for p in eval_ps}
                store_cell(hfid, "historical_alignment", rep, budget, strategy, seed_values, sel_key, logits_h)

        if (task_idx + 1) % 5 == 0 or task_idx == len(tasks) - 1:
            print(f"PBR1A_ROT_PROGRESS rotation={rotation} task={task_idx+1}/{len(tasks)} "
                  f"wall={time.perf_counter()-t_wall0:.1f}s", flush=True)

    # All cell-referenced fits must have a private linear map for prediction reconstruction.
    cell_fit_ids = {cell["fit_id"] for cell in cells}
    missing_maps = sorted(cell_fit_ids - set(model_maps))
    if missing_maps:
        raise RuntimeError(f"missing linear model maps for fits: {missing_maps}")
    if len(model_maps) != len(fit_metadata):
        missing_meta = sorted(set(model_maps) - set(fit_metadata))
        if missing_meta:
            raise RuntimeError(f"model maps without metadata: {missing_meta}")
    for fid, mm in model_maps.items():
        fit_metadata[fid]["linear_input"] = mm["input"]
        fit_metadata[fid]["model_weight_shape"] = list(mm["W"].shape)
    # Save predictions, linear model maps, and result JSON atomically.
    pred_tmp = out_npz + ".tmp.npz"
    np.savez_compressed(pred_tmp, **pred_store)
    os.replace(pred_tmp, out_npz)
    model_arrays = {}
    for fid, mm in model_maps.items():
        model_arrays[f"W__{fid}"] = np.asarray(mm["W"], dtype=np.float64)
        model_arrays[f"b__{fid}"] = np.asarray(mm["b"], dtype=np.float64)
    models_tmp = out_models + ".tmp.npz"
    np.savez_compressed(models_tmp, **model_arrays)
    os.replace(models_tmp, out_models)
    elapsed_wall = time.perf_counter() - t_wall0
    elapsed_cpu = time.process_time() - t_cpu0
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024

    preprocessing_summary = {
        "inertial": {
            "n_train_rows": pre_imu["n_train_rows"],
            "active_dim": pre_imu["active_dim"],
            "dropped_constant_indices": pre_imu["dropped_constant_indices"],
            "valid_rank": pre_imu["valid_rank"],
            "kept_components": pre_imu["kept_components"],
            "rank_tolerance": pre_imu["rank_tolerance"],
            "singular_values": pre_imu["singular_values"].tolist(),
            "component_scale": pre_imu["component_scale"].tolist(),
            "native_mean_abs_max": float(np.max(np.abs(pre_imu["mean"]))),
            "native_scale_min_max": [float(np.min(pre_imu["scale"])), float(np.max(pre_imu["scale"]))],
        },
        "visual": {
            "n_train_rows": pre_video["n_train_rows"],
            "active_dim": pre_video["active_dim"],
            "dropped_constant_indices": pre_video["dropped_constant_indices"],
            "valid_rank": pre_video["valid_rank"],
            "kept_components": pre_video["kept_components"],
            "rank_tolerance": pre_video["rank_tolerance"],
            "singular_values": pre_video["singular_values"].tolist(),
            "component_scale": pre_video["component_scale"].tolist(),
            "native_mean_abs_max": float(np.max(np.abs(pre_video["mean"]))),
            "native_scale_min_max": [float(np.min(pre_video["scale"])), float(np.max(pre_video["scale"]))],
        },
    }
    result = {
        "schema": "pbr1a-rotation-result-v1",
        "rotation": int(rotation),
        "protocol_sha256": proto_sha,
        "roles": roles,
        "config": {
            "boundary_rule": "midpoint j+0.5 in half-open annotation interval else background 0",
            "feature_representations": P.REPRESENTATIONS,
            "alphas": P.RIDGE_ALPHAS.tolist(),
            "operator_rho": P.OPERATOR_RHO,
            "historical_lambda": P.HISTORICAL_LAMBDA,
            "historical_gamma": P.HISTORICAL_GAMMA,
            "historical_horizons": P.HISTORICAL_HORIZONS,
            "pcg_maxiter": P.PCG_MAXITER,
            "pcg_rtol": P.PCG_RTOL,
            "shuffle_rng_base": P.SHUFFLE_RNG_BASE,
            "manifest_rng_base": P.MANIFEST_RNG_BASE,
        },
        "preprocessing": preprocessing_summary,
        "teacher": {
            rep: {
                "model": "multinomial_logistic_C1_balanced",
                "n_iter": teacher[rep]["n_iter"], "converged": teacher[rep]["converged"],
                "classes": teacher[rep]["classes"], "coef_norm": teacher[rep]["coef_norm"],
            } for rep in P.REPRESENTATIONS
        },
        "majority_class": majority_class,
        "cells": cells,
        "fit_metadata": fit_metadata,
        "selection_diagnostics": selection_diagnostics,
        "ridge_sensitivity": sensitivity_records,
        "linear_ridge_logit_equivalence": equivalence_records,
        "runtime": {
            "wall_s": float(elapsed_wall), "cpu_s": float(elapsed_cpu),
            "peak_rss_bytes": int(peak_rss),
            "preprocessing_and_operators_wall_s": float(pre_s),
            "predictions_npz_bytes": int(os.path.getsize(out_npz)),
            "n_cells": len(cells), "n_fits": len(fit_metadata),
        },
    }
    P.save_json_atomic(out_json, result)
    print(f"PBR1A_ROT_DONE rotation={rotation} wall={elapsed_wall:.1f}s cpu={elapsed_cpu:.1f}s "
          f"rss={peak_rss} cells={len(cells)} fits={len(fit_metadata)}", flush=True)


if __name__ == "__main__":
    main()
