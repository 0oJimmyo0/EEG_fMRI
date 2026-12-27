#!/usr/bin/env python3
"""PB-R1B per-rotation CPU worker.

New exploratory scoring only:
- soft-distillation learning curves at 1/3/10/30 min + matched shuffled
  controls (existing verified PB-R1A cells reused after parity reconstruction);
- PCA-dimension x softmax-temperature sensitivity at 3/10 min uniform;
- IMU-only k-center / regularized D-optimal 10 s block selection at 3/10 min
  using PCA16 soft distillation T=1 plus matched supervised IMU references.

No unselected anchor video is loaded during selection; selection functions
receive only IMU block-mean features. Transfer fits never receive labels.
"""
from __future__ import annotations

import argparse
import hashlib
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
PBR1A_STAGE = os.path.abspath(os.path.join(HERE, "..", "pbr1a"))
if PBR1A_STAGE not in sys.path:
    sys.path.insert(0, PBR1A_STAGE)

import pbr1a_common as A  # noqa: E402
import pbr1a_preprocess as PR  # noqa: E402
import pbr1a_core as C  # noqa: E402
import pbr1b_common as B  # noqa: E402
import pbr1b_selection as SEL  # noqa: E402


def verify_protocol():
    proto = B.verify_protocol()
    pbr1a_proto = B.load_json(B.PBR1A_PROTOCOL_PATH)
    if A.sha256_file(B.PBR1A_PROTOCOL_PATH) != B.PBR1A_PROTOCOL_SHA:
        raise RuntimeError("PB-R1A protocol missing/incorrect hash")
    if pbr1a_proto.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-R1A protocol not frozen")
    return proto


def load_sampled_native(pre, participant, modality, rows=None):
    path = A.feature_path(participant, modality)
    raw = np.load(path, allow_pickle=False, mmap_mode="r")
    T_s = A.sampled_T(participant)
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


def pca_features(pre, Z_native, dim_label):
    if dim_label == "native":
        return Z_native
    if dim_label not in B.DIM_LABELS:
        raise ValueError(dim_label)
    d = B.DIM_VALUES[dim_label]
    return B.pca_from_native(pre, Z_native, d)


def fit_all_dims(pre, Z_native):
    out = {"native": Z_native}
    for label in B.DIM_LABELS:
        if label == "native":
            continue
        out[label] = pca_features(pre, Z_native, label)
    return out


def concat_selected_by_anchor(anchor_arrays, anchors):
    return np.concatenate([anchor_arrays[p] for p in anchors], axis=0)


def rows_from_blocks(blocks_by_p, anchors):
    rows = {}
    for p in anchors:
        blocks = sorted(int(b) for b in blocks_by_p[p])
        rr = []
        for b in blocks:
            rr.extend(range(A.BLOCK_ROWS * b, A.BLOCK_ROWS * (b + 1)))
        rows[p] = np.asarray(sorted(rr), dtype=np.int64)
    return rows


def rows_digest(anchors, rows_by_p):
    h = hashlib.sha256()
    for slot, p in enumerate(anchors):
        arr = np.asarray(rows_by_p[p], dtype=np.int64)
        h.update(int(slot).to_bytes(8, "little", signed=False))
        h.update(arr.tobytes())
    return h.hexdigest()


def blocks_sha256(anchors, blocks_by_p):
    h = hashlib.sha256()
    for slot, p in enumerate(anchors):
        arr = np.asarray(sorted(int(x) for x in blocks_by_p[p]), dtype=np.int64)
        h.update(int(slot).to_bytes(8, "little", signed=False))
        h.update(arr.tobytes())
    return h.hexdigest()


def block_feature_sha256(anchors, block_feat_by_p):
    h = hashlib.sha256()
    for slot, p in enumerate(anchors):
        arr = np.ascontiguousarray(block_feat_by_p[p], dtype=np.float64)
        h.update(int(slot).to_bytes(8, "little", signed=False))
        h.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
        h.update(arr.tobytes())
    return h.hexdigest()


def feat_blocks_mean(arr, blocks, n_full_blocks):
    blocks_sorted = sorted(int(b) for b in blocks)
    arr = np.asarray(arr, dtype=np.float64)
    use_n = len(blocks_sorted) * A.BLOCK_ROWS
    if use_n > arr.shape[0]:
        raise ValueError("selected block rows exceed feature rows")
    shape = (len(blocks_sorted), A.BLOCK_ROWS, arr.shape[1])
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


def compute_selection_diagnostics(rotation, diag_key, budget, strategy, blocks_by_p,
                                  rows_by_p, anchors, n_full_by_p, labels_by_p,
                                  feat_native_sel, seed_values):
    cond = None
    labs = np.concatenate([labels_by_p[p][rows_by_p[p]] for p in anchors])
    counts = np.bincount(labs, minlength=B.NUM_CLASSES).astype(np.int64)
    prob = counts.astype(np.float64) / max(int(counts.sum()), 1)
    nz = prob > 0
    entropy = float(-np.sum(prob[nz] * np.log(prob[nz]))) if np.any(nz) else 0.0
    class_redundancy = 1.0 - entropy / float(np.log(B.NUM_CLASSES))
    present = int(np.count_nonzero(counts))
    fg_present = int(np.count_nonzero(counts[1:]))
    prox_vals = []
    for p in anchors:
        blocks = sorted(int(b) for b in blocks_by_p[p])
        n_full = int(n_full_by_p[p])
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
            arr = feat_native_sel[mod][p]
            bm = feat_blocks_mean(arr, blocks_by_p[p], n_full_by_p[p])
            feat_red[mod].append(mean_offdiag_cosine(bm))
    k = len(blocks_by_p[anchors[0]])
    return {
        "schema": "pbr1a-selection-diagnostics-v1",
        "rotation": int(rotation),
        "seed": int(seed_values[0]),
        "condition_key": diag_key,
        "selection_key": diag_key,
        "strategy": strategy,
        "budget": budget,
        "manifest_seeds": [int(s) for s in seed_values],
        "manifest_sha256": None,
        "actual_duration_s": int(rows_by_p[anchors[0]].shape[0] * len(anchors) * A.SAMPLED_STEP_S),
        "n_rows": int(sum(len(rows_by_p[p]) for p in anchors)),
        "blocks_per_anchor": int(k),
        "per_anchor_blocks_rounding_invariant": bool(all(len(blocks_by_p[p]) == k for p in anchors)),
        "class_counts_19": {str(i): int(counts[i]) for i in range(B.NUM_CLASSES)},
        "classes_present_19": present,
        "foreground_classes_present_18": fg_present,
        "class_coverage_19_fraction": float(present / B.NUM_CLASSES),
        "foreground_class_coverage_18_fraction": float(fg_present / A.ACTIVITY_CLASSES),
        "normalized_class_entropy": float(entropy / float(np.log(B.NUM_CLASSES))),
        "class_redundancy": float(class_redundancy),
        "effective_classes": float(np.exp(entropy)),
        "temporal_block_redundancy": temporal_redundancy,
        "feature_redundancy_imu_native": float(np.mean(feat_red["inertial"])),
        "feature_redundancy_video_native": float(np.mean(feat_red["visual"])),
        "note": "post-hoc only; labels/features never used for selection or tuning",
    }


def metrics_close(a, b, atol=B.TOL_ATOL, rtol=B.TOL_RTOL):
    """Compare metric dicts recursively; returns (ok, max_abs_diff)."""
    maxd = 0.0
    ok = True
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False, float("inf")
        for k in a:
            o, d = metrics_close(a[k], b[k], atol, rtol)
            ok = ok and o
            maxd = max(maxd, d)
        return ok, maxd
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False, float("inf")
        for x, y in zip(a, b):
            o, d = metrics_close(x, y, atol, rtol)
            ok = ok and o
            maxd = max(maxd, d)
        return ok, maxd
    if isinstance(a, (bool, str)) or isinstance(b, (bool, str)) or a is None or b is None:
        if a == b:
            return True, 0.0
        return False, float("inf")
    if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        d = abs(int(a) - int(b))
        return d == 0, float(d)
    af = float(a)
    bf = float(b)
    d = abs(af - bf)
    return bool(d <= atol + rtol * abs(bf)), float(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    args = ap.parse_args()
    rotation = int(args.rotation)
    if rotation < 0 or rotation >= B.N_ROTATIONS:
        raise ValueError("invalid rotation")
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    proto = verify_protocol()
    proto_sha = B.sha256_file(B.PROTOCOL_PATH)
    os.makedirs(os.path.join(B.PRIVATE_ROOT, "rotations"), exist_ok=True)
    os.makedirs(os.path.join(B.PRIVATE_ROOT, "predictions"), exist_ok=True)
    os.makedirs(os.path.join(B.PRIVATE_ROOT, "models"), exist_ok=True)
    out_json = os.path.join(B.PRIVATE_ROOT, "rotations", f"rot{rotation}.json")
    out_npz = os.path.join(B.PRIVATE_ROOT, "predictions", f"rot{rotation}.npz")
    out_models = os.path.join(B.PRIVATE_ROOT, "models", f"rot{rotation}.npz")
    if os.path.isfile(out_json) and os.path.isfile(out_npz) and os.path.isfile(out_models):
        old = B.load_json(out_json)
        if old.get("protocol_sha256") == proto_sha and old.get("rotation") == rotation:
            print(f"PBR1B_ROT_SKIP rotation={rotation} existing_complete", flush=True)
            return

    roles = A.rotation_roles(rotation)
    anchors = roles["paired_anchor"]
    eval_ps = roles["eval"]

    # PB-R1A manifests are read-only verified inputs.
    manifests = {}
    manifest_shas = {}
    for seed in B.SEEDS:
        mpath = os.path.join(B.PBR1A_PRIVATE, "manifests", f"rot{rotation}_seed{seed}.json")
        m = B.load_json(mpath)
        A.validate_manifest(m)
        if m["rotation"] != rotation or m["seed"] != seed:
            raise RuntimeError("manifest identity mismatch")
        manifests[seed] = m
        manifest_shas[f"rot{rotation}_seed{seed}"] = m["manifest_sha256"]
    all_shas = {}
    for r in range(B.N_ROTATIONS):
        for seed in B.SEEDS:
            all_shas[f"rot{r}_seed{seed}"] = manifest_shas[f"rot{rotation}_seed{seed}"] if r == rotation else \
                B.load_json(os.path.join(B.PBR1A_PRIVATE, "manifests", f"rot{r}_seed{seed}.json"))["manifest_sha256"]
    master = A.manifest_master_sha(all_shas)
    if master != proto["prerequisites"]["pbr1a_manifest_master_sha256"]:
        raise RuntimeError("PB-R1A manifest master hash mismatch")

    annotations = A.load_annotations()
    labels_by_p = {p: A.midpoint_labels(p, annotations) for p in B.PARTICIPANTS}
    labels_eval = {p: labels_by_p[p] for p in eval_ps}

    # Preprocessing from unpaired pools only (same math as PB-R1A; one eigh for
    # top-128 components, whose prefixes are identical to separate PCA16 calls).
    t_pre0 = time.perf_counter()
    imu_pool_raw = []
    for p in roles["imu_only"]:
        raw = np.load(A.feature_path(p, "inertial"), allow_pickle=False)
        imu_pool_raw.append(np.asarray(raw[::2, :], dtype=np.float64))
        del raw
    pre_imu = PR.fit_modality_preprocessor(imu_pool_raw, pca_dim=128)
    del imu_pool_raw
    video_pool_raw = []
    for p in roles["video_labeled"]:
        raw = np.load(A.feature_path(p, "visual"), allow_pickle=False)
        video_pool_raw.append(np.asarray(raw[::2, :], dtype=np.float64))
        del raw
    pre_video = PR.fit_modality_preprocessor(video_pool_raw, pca_dim=128)
    video_pool_native = [PR.transform_native(pre_video, x) for x in video_pool_raw]
    del video_pool_raw

    pbr1a_rot = B.load_json(os.path.join(B.PBR1A_PRIVATE, "rotations", f"rot{rotation}.json"))
    # Preprocessing parity check against verified PB-R1A PCA16 summary.
    pre_parity = {}
    for mod, pre in (("inertial", pre_imu), ("visual", pre_video)):
        st = pbr1a_rot["preprocessing"][mod]
        sv_ok, sv_err = metrics_close(st["singular_values"], pre["singular_values"][:16].tolist())
        cs_ok, cs_err = metrics_close(st["component_scale"], pre["component_scale"][:16].tolist())
        int_ok = (int(st["n_train_rows"]) == int(pre["n_train_rows"]) and
                  int(st["active_dim"]) == int(pre["active_dim"]) and
                  int(st["valid_rank"]) == int(pre["valid_rank"]))
        pre_parity[mod] = {
            "n_train_rows": int(pre["n_train_rows"]),
            "active_dim": int(pre["active_dim"]),
            "valid_rank_128": int(pre["valid_rank"]),
            "kept_components_128": int(pre["kept_components"]),
            "pca16_singular_values_parity": bool(sv_ok),
            "pca16_component_scale_parity": bool(cs_ok),
            "pca16_integer_fields_parity": bool(int_ok),
            "max_abs_diff_singular_values": float(sv_err),
            "max_abs_diff_component_scale": float(cs_err),
            "rank_tolerance": float(pre["rank_tolerance"]),
        }
        if not (sv_ok and cs_ok and int_ok):
            raise RuntimeError(f"preprocessing parity failure {mod}")

    # Teachers: native/PCA16 read verified PB-R1A model maps; new PCA dims fit
    # with exactly PB-R1A logistic configuration on video-labeled pool only.
    pbr1a_models = np.load(os.path.join(B.PBR1A_PRIVATE, "models", f"rot{rotation}.npz"))
    y_vid_train = np.concatenate([labels_by_p[p] for p in roles["video_labeled"]])
    teachers = {}
    teacher_meta = {}
    for rep in ("native", "pca16"):
        wk = f"W__supervised_video_{rep}"
        bk = f"b__supervised_video_{rep}"
        Wt = np.asarray(pbr1a_models[wk], dtype=np.float64).copy()
        bt = np.asarray(pbr1a_models[bk], dtype=np.float64).copy()
        teachers[rep] = {"W": Wt, "b": bt}
        tm = dict(pbr1a_rot["teacher"][rep])
        tm["source"] = "reused_verified_pbr1a_teacher_map"
        teacher_meta[rep] = tm
    for label in ("pca8", "pca32", "pca64", "pca128"):
        d = B.DIM_VALUES[label]
        Xv = np.concatenate([B.pca_from_native(pre_video, z, d) for z in video_pool_native], axis=0)
        fit = C.fit_logistic(Xv, y_vid_train)
        del Xv
        teachers[label] = {"W": fit["W"], "b": fit["b"]}
        teacher_meta[label] = {
            "model": "multinomial_logistic_C1_balanced",
            "source": "fitted_new_pca_dim_pbr1b",
            "pca_dim": int(d),
            "n_iter": fit["n_iter"],
            "converged": bool(fit["converged"]),
            "classes": fit["classes"],
            "coef_norm": float(fit["coef_norm"]),
            "solver": fit["solver"],
        }
        del fit
    del video_pool_native

    # Evaluation features for all dims (IMU only; evaluation video not needed).
    eval_imu_dims = {label: {} for label in B.DIM_LABELS}
    for p in eval_ps:
        zn = load_sampled_native(pre_imu, p, "inertial", None)
        for label in B.DIM_LABELS:
            eval_imu_dims[label][p] = pca_features(pre_imu, zn, label) if label != "native" else zn
        del zn
    teacher_quality_eval_video = None  # privileged teacher audit lives in task1 script

    # Reused PB-R1A cells parity reconstruction from stored verified model maps.
    pbr1a_pred = np.load(os.path.join(B.PBR1A_PRIVATE, "predictions", f"rot{rotation}.npz"))
    reused_fit_rep = {}
    reused_cells = []
    for cell in pbr1a_rot["cells"]:
        method = cell["method"]
        budget = cell["budget"]
        strategy = cell["strategy"]
        keep = False
        if method == "soft_distill" and (budget == "all" or budget == "3m"):
            keep = True
        elif method == "soft_distill_shuffled" and budget == "all":
            keep = True
        elif method == "matched_labeled_imu":
            keep = True
        if not keep:
            continue
        fid = cell["fit_id"]
        rep = cell["representation"]
        reused_fit_rep[fid] = rep
        reused_cells.append(cell)
    reused_preds_ok = True
    reused_metrics_ok = True
    reused_max_metric_diff = 0.0
    reused_predictions_checked = 0
    reused_metric_entries_checked = 0
    reused_fit_metrics = {}
    for fid, rep in sorted(reused_fit_rep.items()):
        Wm = np.asarray(pbr1a_models[f"W__{fid}"], dtype=np.float64)
        bm = np.asarray(pbr1a_models[f"b__{fid}"], dtype=np.float64)
        mets = {}
        for p in eval_ps:
            Xev = eval_imu_dims[rep][p]
            if Wm.shape[1] != Xev.shape[1]:
                raise RuntimeError(f"reused map dimension mismatch {fid}")
            lg = Xev @ Wm.T + bm[None, :]
            pred = C.argmax_first(lg).astype(np.int8)
            stored = pbr1a_pred[f"{fid}|{p}"]
            reused_predictions_checked += 1
            if not np.array_equal(pred, stored):
                reused_preds_ok = False
            mets[p] = C.compute_metrics(labels_eval[p], pred.astype(np.int64))
        reused_fit_metrics[fid] = mets
    for cell in reused_cells:
        fid = cell["fit_id"]
        for p, met in cell["metrics_by_participant"].items():
            ok, err = metrics_close(met, reused_fit_metrics[fid][p])
            reused_metric_entries_checked += 1
            reused_max_metric_diff = max(reused_max_metric_diff, err)
            if not ok:
                reused_metrics_ok = False
    reused_parity = {
        "n_reused_cells_checked": len(reused_cells),
        "n_reused_fits_checked": len(reused_fit_rep),
        "n_predictions_checked": reused_predictions_checked,
        "n_metric_entries_checked": reused_metric_entries_checked,
        "predictions_all_exact": bool(reused_preds_ok),
        "metrics_all_close": bool(reused_metrics_ok),
        "max_abs_metric_diff": float(reused_max_metric_diff),
    }
    if not (reused_preds_ok and reused_metrics_ok):
        raise RuntimeError("reused PB-R1A parity check failed")
    pbr1a_models.close()
    del pbr1a_models

    # Full candidate anchor IMU block features for IMU-only selection (no video).
    anchor_block_feat = {}
    anchor_n_full = {}
    for p in anchors:
        zn_full = load_sampled_native(pre_imu, p, "inertial", None)
        n_full = int(A.sampled_T(p) // A.BLOCK_ROWS)
        z16_full = B.pca_from_native(pre_imu, zn_full, 16)
        anchor_block_feat[p] = SEL.block_means_from_rows(z16_full, n_full, A.BLOCK_ROWS)
        anchor_n_full[p] = n_full
        del zn_full, z16_full
    candidate_pool_sha = hashlib.sha256(
        json.dumps({p: int(anchor_n_full[p]) for p in anchors}, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    candidate_block_feat_sha = block_feature_sha256(anchors, anchor_block_feat)

    # Precompute deterministic new selection orders (max 20 blocks nested).
    new_selection_orders = {}
    selection_records = {}
    selection_diagnostics = {}
    for method in B.SELECTION_METHODS:
        for p in anchors:
            new_selection_orders[(method, p)] = SEL.selection_order(
                anchor_block_feat[p], method, lam=B.DOPTIMAL_LAMBDA, max_blocks=B.MAX_SELECTION_BLOCKS
            )
    for budget in B.SELECTION_BUDGETS:
        k = int(A.BLOCKS_PER_ANCHOR[budget])
        for method in B.SELECTION_METHODS:
            blocks_by_p = {p: sorted(int(b) for b in new_selection_orders[(method, p)][:k]) for p in anchors}
            rows_by_p = rows_from_blocks(blocks_by_p, anchors)
            key = f"{budget}_{method}"
            selection_records[key] = {
                "schema": "pbr1b-imu-selection-record-v1",
                "rotation": int(rotation),
                "method": method,
                "budget": budget,
                "blocks_per_anchor": k,
                "duration_s": int(sum(len(rows_by_p[p]) for p in anchors) * A.SAMPLED_STEP_S),
                "n_rows": int(sum(len(rows_by_p[p]) for p in anchors)),
                "selected_blocks": {p: blocks_by_p[p] for p in anchors},
                "greedy_order_prefix": {p: [int(x) for x in new_selection_orders[(method, p)][:k]] for p in anchors},
                "greedy_order_max20": {p: [int(x) for x in new_selection_orders[(method, p)]] for p in anchors},
                "selected_rows_sha256": rows_digest(anchors, rows_by_p),
                "selected_blocks_sha256": blocks_sha256(anchors, blocks_by_p),
                "candidate_pool_sha256": candidate_pool_sha,
                "candidate_block_feature_sha256": candidate_block_feat_sha,
                "candidate_n_full_blocks": {p: int(anchor_n_full[p]) for p in anchors},
                "block_rows": int(A.BLOCK_ROWS),
                "block_seconds": int(A.BLOCK_SECONDS),
                "selection_inputs": "IMU-only standardized PCA16 full-block means; no video or labels accessed",
                "doptimal_lambda": float(B.DOPTIMAL_LAMBDA) if method == "doptimal_imu" else None,
                "deterministic": True,
                "label_blind": True,
                "no_unselected_video_access": True,
            }

    # Output stores (new fits only).
    new_cells = []
    sensitivity_cells = []
    fit_metadata = {}
    pred_store = {}
    model_maps = {}
    selection_condition_rows = {}
    for key, rec in selection_records.items():
        selection_condition_rows[key] = rows_from_blocks(rec["selected_blocks"], anchors)

    def register_map(fid, W, b):
        W = np.asarray(W, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64).reshape(-1)
        if W.ndim != 2 or W.shape[0] != B.NUM_CLASSES or b.shape != (B.NUM_CLASSES,):
            raise ValueError(f"linear map shape invalid {fid}")
        model_maps[fid] = {"W": W, "b": b}

    def store_predictions(fid, logits_by_p):
        mets = {}
        for p in eval_ps:
            lg = np.asarray(logits_by_p[p], dtype=np.float64)
            pred = C.argmax_first(lg).astype(np.int8)
            pred_store[f"{fid}|{p}"] = pred
            mets[p] = C.compute_metrics(labels_eval[p], pred.astype(np.int64))
        return mets

    # Cache features per selected-row condition (only selected rows loaded).
    def load_condition_rows(rows_by_p):
        imu_native = {}
        vid_native = {}
        labs_anchor = {}
        for p in anchors:
            rows = rows_by_p[p]
            imu_native[p] = load_sampled_native(pre_imu, p, "inertial", rows)
            vid_native[p] = load_sampled_native(pre_video, p, "visual", rows)
            labs_anchor[p] = labels_by_p[p][rows]
        return imu_native, vid_native, labs_anchor

    def fit_soft_task(fid, dim_label, temp, X_imu, Y_vid, teacher, cell_info, n_rows):
        logits_t = Y_vid @ teacher["W"].T + teacher["b"][None, :]
        if float(temp) == 1.0:
            Psoft = C.softmax_np(logits_t)
        else:
            Psoft = C.softmax_np(logits_t / float(temp))
        sd = C.fit_soft_distillation(X_imu, Psoft)
        register_map(fid, sd["W"].T, sd["b"])
        logits_eval = {p: C.predict_soft_distill(sd, eval_imu_dims[dim_label][p]) for p in eval_ps}
        mets = store_predictions(fid, logits_eval)
        meta = {
            "method": cell_info["method"],
            "representation": cell_info["representation"],
            "dim_label": dim_label,
            "temperature": float(temp),
            "C": float(sd["C"]),
            "success": bool(sd["success"]),
            "status": int(sd["status"]),
            "message": str(sd["message"]),
            "nit": int(sd["nit"]),
            "fun": float(sd["fun"]),
            "grad_inf_norm": float(sd["grad_inf_norm"]) if sd["grad_inf_norm"] is not None else None,
            "function_calls": int(sd["function_calls"]),
            "n_rows": int(n_rows),
            "n_features": int(X_imu.shape[1]),
            "linear_input": "imu",
            "model_weight_shape": [19, int(X_imu.shape[1])],
            "maxiter": B.SOFT_MAXITER,
            "ftol": B.SOFT_FTOL,
            "gtol": B.SOFT_GTOL,
            "optimizer": "scipy_L-BFGS-B",
        }
        return meta, mets

    def fit_matched_task(fid, X_imu, labels_anchor, cell_info, n_rows):
        m = C.fit_logistic(X_imu, labels_anchor)
        register_map(fid, m["W"], m["b"])
        logits_eval = {p: C.predict_logits(m, eval_imu_dims["pca16"][p]) for p in eval_ps}
        mets = store_predictions(fid, logits_eval)
        meta = {
            "method": cell_info["method"],
            "representation": cell_info["representation"],
            "n_rows": int(n_rows),
            "n_iter": m["n_iter"],
            "converged": bool(m["converged"]),
            "classes": m["classes"],
            "coef_norm": float(m["coef_norm"]),
            "linear_input": "imu",
            "model_weight_shape": [19, int(X_imu.shape[1])],
        }
        return meta, mets

    # Build condition list: 4 budgets x strategies x selection seeds + 4 new selection conditions.
    conditions = []
    for budget in B.LEARNING_BUDGETS:
        for strategy in B.STRATEGIES:
            if strategy == "random":
                for seed in B.SEEDS:
                    conditions.append({
                        "kind": "manifest", "budget": budget, "strategy": strategy,
                        "sel_seed": int(seed), "key": f"{budget}_{strategy}_seed{seed}",
                        "manifest": manifests[int(seed)],
                        "cond_key": f"{budget}_{strategy}",
                    })
            else:
                conditions.append({
                    "kind": "manifest", "budget": budget, "strategy": strategy,
                    "sel_seed": int(B.SEEDS[0]), "key": f"{budget}_{strategy}",
                    "manifest": manifests[int(B.SEEDS[0])],
                    "cond_key": f"{budget}_{strategy}",
                })
    for budget in B.SELECTION_BUDGETS:
        for method in B.SELECTION_METHODS:
            conditions.append({
                "kind": "new_selection", "budget": budget, "strategy": method,
                "sel_seed": None, "key": f"{budget}_{method}",
                "manifest": None, "cond_key": f"{budget}_{method}",
            })

    # Existing PB-R1A metrics for sensitivity T=1 reuse references.
    pbr1a_cell_lookup = {}
    for cell in pbr1a_rot["cells"]:
        cid = A.selected_condition_key(cell["budget"], cell["strategy"])
        pbr1a_cell_lookup[(cid, cell["representation"], cell["method"])] = cell

    for cond in conditions:
        budget = cond["budget"]
        strategy = cond["strategy"]
        key = cond["key"]
        if cond["kind"] == "manifest":
            rows_by_p = A.manifest_selected_rows(cond["manifest"], cond["cond_key"])
        else:
            rows_by_p = selection_condition_rows[key]
        imu_nat_by_p, vid_nat_by_p, labs_anchor_by_p = load_condition_rows(rows_by_p)
        n_rows = int(sum(len(rows_by_p[p]) for p in anchors))
        # Native and PCA16 concatenated matrices (for soft-distill learning curve).
        X_nat_by_p = {p: imu_nat_by_p[p] for p in anchors}
        Y_nat_by_p = {p: vid_nat_by_p[p] for p in anchors}
        labels_anchor_concat = np.concatenate([labs_anchor_by_p[p] for p in anchors])

        # Helper to get dimension features for this condition lazily and cache.
        dim_feat_cache = {"native": (X_nat_by_p, Y_nat_by_p)}

        def get_dim_feat(dim_label):
            if dim_label in dim_feat_cache:
                return dim_feat_cache[dim_label]
            Xp = {p: pca_features(pre_imu, X_nat_by_p[p], dim_label) for p in anchors}
            Yp = {p: pca_features(pre_video, Y_nat_by_p[p], dim_label) for p in anchors}
            dim_feat_cache[dim_label] = (Xp, Yp)
            return Xp, Yp

        def concat_X(dim_label):
            Xp, _ = get_dim_feat(dim_label)
            return np.concatenate([Xp[p] for p in anchors], axis=0)

        def concat_Y(dim_label):
            _, Yp = get_dim_feat(dim_label)
            return np.concatenate([Yp[p] for p in anchors], axis=0)

        # ---- Learning curve paired cells (new only at 1m/10m/30m) ----
        paired_new = (cond["kind"] == "manifest" and budget in ("1m", "10m", "30m"))
        if paired_new:
            for rep in ("native", "pca16"):
                X_imu = concat_X(rep)
                Y_vid = concat_Y(rep)
                if strategy == "random":
                    s = int(cond["sel_seed"])
                    fid = f"sd_{budget}_random_s{s}_{rep}"
                    cell_info = {
                        "method": "soft_distill", "representation": rep,
                        "budget": budget, "strategy": strategy,
                        "seeds": [s], "selection_key": f"{budget}_random_seed{s}",
                        "fit_id": fid, "temperature": 1.0,
                    }
                else:
                    fid = f"sd_{budget}_{strategy}_{rep}"
                    cell_info = {
                        "method": "soft_distill", "representation": rep,
                        "budget": budget, "strategy": strategy,
                        "seeds": [int(x) for x in B.SEEDS], "selection_key": f"{budget}_{strategy}",
                        "fit_id": fid, "temperature": 1.0,
                    }
                meta, mets = fit_soft_task(fid, rep, 1.0, X_imu, Y_vid, teachers[rep], cell_info, n_rows)
                fit_metadata[fid] = meta
                cell = dict(cell_info)
                cell["metrics_by_participant"] = mets
                cell["new"] = True
                new_cells.append(cell)

        # ---- Matched shuffled controls at every budget/strategy/seed ----
        if cond["kind"] == "manifest":
            for rep in ("native", "pca16"):
                X_imu = concat_X(rep)
                Y_vid = concat_Y(rep)
                if strategy == "random":
                    seeds_to_run = [int(cond["sel_seed"])]
                else:
                    seeds_to_run = [int(s) for s in B.SEEDS]
                for s in seeds_to_run:
                    perm = A.rng_for([B.SHUFFLE_RNG_BASE, int(s), int(rotation)]).permutation(n_rows)
                    Y_shuf = Y_vid[perm]
                    if strategy == "random":
                        fid = f"sds_{budget}_random_s{s}_{rep}"
                        cell_info = {
                            "method": "soft_distill_shuffled", "representation": rep,
                            "budget": budget, "strategy": strategy,
                            "seeds": [s], "selection_key": f"{budget}_random_seed{s}",
                            "fit_id": fid, "temperature": 1.0,
                        }
                    else:
                        fid = f"sds_{budget}_{strategy}_s{s}_{rep}"
                        cell_info = {
                            "method": "soft_distill_shuffled", "representation": rep,
                            "budget": budget, "strategy": strategy,
                            "seeds": [s], "selection_key": f"{budget}_{strategy}",
                            "fit_id": fid, "temperature": 1.0,
                        }
                    meta, mets = fit_soft_task(fid, rep, 1.0, X_imu, Y_shuf, teachers[rep], cell_info, n_rows)
                    meta["shuffle_seed"] = int(s)
                    meta["RNG_key"] = [B.SHUFFLE_RNG_BASE, int(s), int(rotation)]
                    fit_metadata[fid] = meta
                    cell = dict(cell_info)
                    cell["metrics_by_participant"] = mets
                    cell["new"] = True
                    new_cells.append(cell)

        # ---- Sensitivity grid (only 3m/10m uniform deterministic) ----
        if strategy == "uniform" and budget in B.SENSITIVITY_BUDGETS and cond["kind"] == "manifest":
            for dim_label in B.DIM_LABELS:
                Xp = concat_X(dim_label)
                Yp = concat_Y(dim_label)
                for temp in B.TEMPERATURES:
                    # T=1 native/pca16 at 3m reused PB-R1A; at 10m reuse new learning cell.
                    sens_key = f"{budget}_uniform_{dim_label}_T{temp}"
                    if dim_label in ("native", "pca16") and int(temp) == 1:
                        if budget == "3m":
                            old = pbr1a_cell_lookup.get(("3m_uniform", dim_label, "soft_distill"))
                            if old is None:
                                raise RuntimeError("missing PB-R1A 3m uniform reference cell")
                            sensitivity_cells.append({
                                "sensitivity_key": sens_key, "method": "soft_distill",
                                "representation": dim_label, "dim_label": dim_label,
                                "budget": budget, "strategy": "uniform", "temperature": 1.0,
                                "fit_id": old["fit_id"], "seeds": [int(x) for x in B.SEEDS],
                                "metrics_by_participant": old["metrics_by_participant"],
                                "source": "reused_verified_pbr1a_cell",
                            })
                            continue
                        else:
                            fid = f"sd_{budget}_uniform_{dim_label}"
                            # Must already be created as a learning paired cell in this condition.
                            if fid not in fit_metadata:
                                raise RuntimeError("missing new 10m uniform learning cell for sensitivity reuse")
                            # retrieve metrics from newly appended cell
                            new_cell = [c for c in new_cells if c["fit_id"] == fid][-1]
                            sensitivity_cells.append({
                                "sensitivity_key": sens_key, "method": "soft_distill",
                                "representation": dim_label, "dim_label": dim_label,
                                "budget": budget, "strategy": "uniform", "temperature": 1.0,
                                "fit_id": fid, "seeds": [int(x) for x in B.SEEDS],
                                "metrics_by_participant": new_cell["metrics_by_participant"],
                                "source": "new_learning_cell_reused",
                            })
                            continue
                    fid = f"sens_{budget}_uniform_{dim_label}_T{temp}"
                    cell_info = {
                        "method": "soft_distill", "representation": dim_label,
                        "budget": budget, "strategy": "uniform",
                        "seeds": [int(x) for x in B.SEEDS], "selection_key": f"{budget}_uniform",
                        "fit_id": fid, "temperature": float(temp),
                    }
                    meta, mets = fit_soft_task(
                        fid, dim_label, float(temp), Xp, Yp, teachers[dim_label], cell_info, n_rows
                    )
                    meta["sensitivity_key"] = sens_key
                    fit_metadata[fid] = meta
                    sensitivity_cells.append({
                        "sensitivity_key": sens_key, "method": "soft_distill",
                        "representation": dim_label, "dim_label": dim_label,
                        "budget": budget, "strategy": "uniform", "temperature": float(temp),
                        "fit_id": fid, "seeds": [int(x) for x in B.SEEDS],
                        "metrics_by_participant": mets, "source": "new_fit",
                    })

        # ---- New IMU-only selection conditions ----
        if cond["kind"] == "new_selection":
            method = strategy
            key_sel = f"{budget}_{method}"
            k = int(A.BLOCKS_PER_ANCHOR[budget])
            blocks_by_p = selection_records[key_sel]["selected_blocks"]
            Xp = concat_X("pca16")
            Yp = concat_Y("pca16")
            # soft distillation PCA16 T=1
            fid = f"sd_{budget}_{method}_pca16"
            cell_info = {
                "method": "soft_distill", "representation": "pca16",
                "budget": budget, "strategy": method,
                "seeds": [int(x) for x in B.SEEDS], "selection_key": key_sel,
                "fit_id": fid, "temperature": 1.0,
            }
            meta, mets = fit_soft_task(fid, "pca16", 1.0, Xp, Yp, teachers["pca16"], cell_info, n_rows)
            fit_metadata[fid] = meta
            cell = dict(cell_info)
            cell["metrics_by_participant"] = mets
            cell["new"] = True
            new_cells.append(cell)
            # matched supervised IMU reference on exact selected rows (privileged labels)
            mfid = f"mli_{budget}_{method}_pca16"
            cell_info_m = {
                "method": "matched_labeled_imu", "representation": "pca16",
                "budget": budget, "strategy": method,
                "seeds": [int(x) for x in B.SEEDS], "selection_key": key_sel,
                "fit_id": mfid,
            }
            meta_m, mets_m = fit_matched_task(mfid, Xp, labels_anchor_concat, cell_info_m, n_rows)
            fit_metadata[mfid] = meta_m
            cell_m = dict(cell_info_m)
            cell_m["metrics_by_participant"] = mets_m
            cell_m["new"] = True
            new_cells.append(cell_m)
            # post-hoc diagnostics
            feat_native_sel = {
                "inertial": {p: X_nat_by_p[p] for p in anchors},
                "visual": {p: Y_nat_by_p[p] for p in anchors},
            }
            diag = compute_selection_diagnostics(
                rotation, key_sel, budget, method, blocks_by_p, rows_by_p, anchors,
                anchor_n_full, labels_by_p, feat_native_sel, B.SEEDS
            )
            diag["manifest_sha256"] = selection_records[key_sel]["selected_rows_sha256"]
            selection_diagnostics[key_sel] = diag

    # Save prediction/model artifacts atomically.
    pred_tmp = out_npz + ".tmp.npz"
    np.savez_compressed(pred_tmp, **pred_store)
    os.replace(pred_tmp, out_npz)
    model_arrays = {}
    for fid, mm in model_maps.items():
        model_arrays[f"W__{fid}"] = mm["W"]
        model_arrays[f"b__{fid}"] = mm["b"]
    mod_tmp = out_models + ".tmp.npz"
    np.savez_compressed(mod_tmp, **model_arrays)
    os.replace(mod_tmp, out_models)

    elapsed_wall = time.perf_counter() - t_wall0
    elapsed_cpu = time.process_time() - t_cpu0
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    result = {
        "schema": "pbr1b-rotation-result-v1",
        "rotation": int(rotation),
        "protocol_sha256": proto_sha,
        "roles": roles,
        "preprocessing_parity": pre_parity,
        "preprocessing_128_summary": {
            mod: {
                "n_train_rows": int(pre["n_train_rows"]),
                "active_dim": int(pre["active_dim"]),
                "valid_rank": int(pre["valid_rank"]),
                "kept_components": int(pre["kept_components"]),
                "singular_values_top128": [float(x) for x in pre["singular_values"]],
                "component_scale_top128": [float(x) for x in pre["component_scale"]],
                "rank_tolerance": float(pre["rank_tolerance"]),
            } for mod, pre in (("inertial", pre_imu), ("visual", pre_video))
        },
        "teacher_meta": teacher_meta,
        "reused_pbr1a_parity": reused_parity,
        "new_cells": new_cells,
        "sensitivity_cells": sensitivity_cells,
        "fit_metadata": fit_metadata,
        "selection_records": selection_records,
        "selection_diagnostics": selection_diagnostics,
        "config": {
            "learning_budgets": B.LEARNING_BUDGETS,
            "strategies": B.STRATEGIES,
            "dim_labels": B.DIM_LABELS,
            "temperatures": B.TEMPERATURES,
            "selection_methods": B.SELECTION_METHODS,
            "selection_budgets": B.SELECTION_BUDGETS,
            "doptimal_lambda": B.DOPTIMAL_LAMBDA,
            "max_selection_blocks": B.MAX_SELECTION_BLOCKS,
            "soft_C": B.SOFT_C,
            "soft_maxiter": B.SOFT_MAXITER,
            "soft_ftol": B.SOFT_FTOL,
            "soft_gtol": B.SOFT_GTOL,
            "shuffle_rng_base": B.SHUFFLE_RNG_BASE,
        },
        "counts": {
            "n_new_cells": len(new_cells),
            "n_sensitivity_cells": len(sensitivity_cells),
            "n_new_fits": len(fit_metadata),
            "n_new_prediction_keys": len(pred_store),
            "n_new_model_maps": len(model_maps),
        },
        "runtime": {
            "wall_s": float(elapsed_wall),
            "cpu_s": float(elapsed_cpu),
            "peak_rss_bytes": int(peak_rss),
            "preprocessing_teacher_wall_s": float(time.perf_counter() - t_pre0),
            "predictions_npz_bytes": int(os.path.getsize(out_npz)),
            "models_npz_bytes": int(os.path.getsize(out_models)),
        },
    }
    B.save_json_atomic(out_json, result)
    print(f"PBR1B_ROT_DONE rotation={rotation} wall={elapsed_wall:.1f}s cpu={elapsed_cpu:.1f}s "
          f"rss={peak_rss} new_fits={len(fit_metadata)} new_cells={len(new_cells)} "
          f"sens_cells={len(sensitivity_cells)}", flush=True)


if __name__ == "__main__":
    main()
