#!/usr/bin/env python3
"""CMJ-0C2 Task 2c: fit secondary source-synthetic-supervised 9-class logistic detectors.

Known-corruption classification only (clean + eight synthetic corruption conditions); uses source-fit role
features/labels, selects on source-select role, never opens validation features or labels.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
_CMJ0B = _HERE.parent / "cmj0b"
for _p in (str(_CMJ0B), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cmj0c2_common as C  # noqa: E402
import cmj0c2_train as T  # noqa: E402
from extract_embeddings import verify_protocol  # noqa: E402
from cmj0b_access import DEFAULT_CACHE_ROOT, read_labels  # noqa: E402


def std_apply(X, mean, std):
    return ((np.asarray(X, dtype=np.float32) - mean[None, :]) / (std[None, :] + np.float32(1e-8))).astype(np.float32)


def role_indices(offsets, ids, role_ids):
    rs = set(role_ids); out = []
    for i, sid in enumerate(ids):
        if sid in rs:
            out.extend(range(int(offsets[i]), int(offsets[i + 1])))
    return np.asarray(out, dtype=np.int64)


def build_quality_supervised_blocks(q_clean, q_corr, idx, roles_mods=C.MODALITIES):
    """q_clean (N,4,9), q_corr (N,8,9), idx epoch indices -> list of 9 blocks (len(idx),36)."""
    clean_flat = q_clean[idx].reshape(len(idx), 36).astype(np.float32)
    blocks = []
    for si, stream in enumerate(C.STREAMS):
        if stream == "clean":
            blocks.append(clean_flat.copy())
        else:
            ci = C.CONDITION_INDEX[stream]
            target = C.CONDITION_TARGET[stream]
            mi = C.MODALITIES.index(target)
            b = clean_flat.copy()
            b[:, mi * 9:(mi + 1) * 9] = q_corr[idx, ci, :].astype(np.float32)
            blocks.append(b)
    return blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "CMJ_0C2_PROTOCOL_FROZEN.json"))
    ap.add_argument("--features-dir", required=True)
    ap.add_argument("--quality-dir", required=True)
    ap.add_argument("--supervised-features-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    t_start = time.time()
    proto_path = Path(args.protocol); proto = json.loads(proto_path.read_text())
    verify_protocol(proto, proto_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("supervised detector fitting expects GPU")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    feats_dir = Path(args.features_dir); qual_dir = Path(args.quality_dir)
    sup_dir = Path(args.supervised_features_dir)
    out_dir = Path(args.out_dir); models_dir = out_dir / "models"; models_dir.mkdir(parents=True, exist_ok=True)
    rm = json.loads((_HERE / "CMJ_0C2_ROLE_MANIFEST.json").read_text())
    src_ids = sorted(rm["fit"] + rm["select"] + rm["calibrate"])
    ext_meta = json.loads((feats_dir / "extraction_metadata_v1.json").read_text())
    offsets = np.asarray(ext_meta["source_train_offsets"], dtype=np.int64); n_src = int(offsets[-1])
    labels = np.concatenate([read_labels(Path(args.cache_root), "source_train", sid, allow_dev_test_labels=False).astype(np.int64) for sid in src_ids])
    fit_idx = role_indices(offsets, src_ids, rm["fit"]); sel_idx = role_indices(offsets, src_ids, rm["select"])
    subject_of_epoch = np.zeros(n_src, dtype=np.int64)
    for i in range(len(src_ids)):
        subject_of_epoch[offsets[i]:offsets[i + 1]] = i
    fit_subj_blocks = [subject_of_epoch[fit_idx] for _ in C.STREAMS]
    sel_subj_blocks = [subject_of_epoch[sel_idx] for _ in C.STREAMS]
    subj_fit_all = np.concatenate(fit_subj_blocks, axis=0)
    subj_sel_all = np.concatenate(sel_subj_blocks, axis=0)
    y_fit_all = np.concatenate([np.full(len(fit_idx), si, dtype=np.int64) for si in range(9)])
    y_sel_all = np.concatenate([np.full(len(sel_idx), si, dtype=np.int64) for si in range(9)])
    # Quality feature matrix built once from compact source indicators.
    q_npz = np.load(qual_dir / "source_quality_features_v1.npz", allow_pickle=False)
    q_clean = q_npz["clean"]; q_corr = q_npz["corrupted_target"]
    q_fit_blocks = build_quality_supervised_blocks(q_clean, q_corr, fit_idx)
    q_sel_blocks = build_quality_supervised_blocks(q_clean, q_corr, sel_idx)
    qual_fit_raw = np.concatenate(q_fit_blocks, axis=0)
    qual_sel_raw = np.concatenate(q_sel_blocks, axis=0)
    q_xmean, q_xstd = C.standardize_fit(qual_fit_raw)
    qual_fit_std = std_apply(qual_fit_raw, q_xmean, q_xstd)
    qual_sel_std = std_apply(qual_sel_raw, q_xmean, q_xstd)
    del q_fit_blocks, q_sel_blocks, qual_fit_raw, qual_sel_raw
    meta = {
        "schema": "cmj0c2-fit-supervised-detector-metadata-v1", "status": "SUPERVISED_DETECTORS_COMPLETE",
        "protocol_sha256": C.sha256_file(proto_path), "role_manifest_sha256": C.sha256_file(_HERE / "CMJ_0C2_ROLE_MANIFEST.json"),
        "feature_sets": {
            "residual": {"dim": 4, "definition": "4 primary-ridge clean-calibrated target residual anomaly scores"},
            "quality": {"dim": 36, "definition": "4 modalities x 9 simple signal-quality indicators"},
        },
        "classes": C.STREAMS,
        "training_protocol": {"architecture": "Linear(input_dim,9)", "optimizer": "AdamW", "lr": C.TRAIN_LR,
                              "betas": list(C.TRAIN_BETAS), "eps": C.TRAIN_EPS, "batch_size": C.BATCH_SIZE,
                              "max_epochs": C.MAX_EPOCHS, "patience": C.PATIENCE, "weight_decay_grid": C.DETECTOR_WD_GRID,
                              "selection_metric": "select-role participant-mean 9-class known-corruption macro-F1",
                              "tie_rule": "wd grid ties within 1e-12 favor larger weight_decay; epoch ties keep earliest epoch"},
        "validation_features_or_labels_loaded": False, "labels_loaded": "source_train_only",
        "fit_samples": int(qual_fit_std.shape[0]), "select_samples": int(qual_sel_std.shape[0]),
        "seeds": {},
    }
    for seed in C.SEEDS:
        res_npz = np.load(sup_dir / f"source_residual_features_s{seed}.npz", allow_pickle=False)["scores"]  # (9,N,4)
        res_fit_raw = np.concatenate([res_npz[si][fit_idx] for si in range(9)], axis=0).astype(np.float32)
        res_sel_raw = np.concatenate([res_npz[si][sel_idx] for si in range(9)], axis=0).astype(np.float32)
        r_xmean, r_xstd = C.standardize_fit(res_fit_raw)
        res_fit_std = std_apply(res_fit_raw, r_xmean, r_xstd)
        res_sel_std = std_apply(res_sel_raw, r_xmean, r_xstd)
        seed_models = {}
        for feat_name, dim, Xfit, Xsel, xm, xs, tagbase in (
            ("residual", 4, res_fit_std, res_sel_std, r_xmean, r_xstd, 500),
            ("quality", 36, qual_fit_std, qual_sel_std, q_xmean, q_xstd, 600),
        ):
            res = T.train_classifier_protocol(
                Xfit, y_fit_all, Xsel, y_sel_all, subj_sel_all,
                lambda: nn.Linear(dim, 9), C.DETECTOR_WD_GRID, seed=seed, tag=tagbase, device=device, n_classes=9)
            seed_models[feat_name] = {
                "state_dict": res["state_dict"], "xmean": xm, "xstd": xs,
                "best_epoch": res["best_epoch"], "best_select_metric": res["best_select_metric"],
                "selected_weight_decay": res["selected_weight_decay"],
                "candidate_results": res["candidate_results"], "classes": C.STREAMS,
            }
            meta["seeds"][f"{seed}:{feat_name}"] = {
                "best_epoch": res["best_epoch"], "best_select_metric": res["best_select_metric"],
                "selected_weight_decay": res["selected_weight_decay"],
                "weight_decay_grid": C.DETECTOR_WD_GRID,
            }
            print(f"[supervised detector seed {seed} {feat_name}] metric={res['best_select_metric']:.6f} elapsed={time.time()-t_start:.1f}s", flush=True)
        torch.save(seed_models, Path(models_dir) / f"supervised_detectors_s{seed}.pt")
        del res_npz, res_fit_raw, res_sel_raw, res_fit_std, res_sel_std
    if not np.isfinite(qual_fit_std).all() or not np.isfinite(qual_sel_std).all():
        raise RuntimeError("non-finite standardized quality features")
    meta["elapsed_seconds"] = float(time.time() - t_start)
    meta["device"] = torch.cuda.get_device_name(0)
    Path(out_dir, "fit_supervised_detector_metadata_v1.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"status": "SUPERVISED_DETECTORS_COMPLETE", "elapsed_seconds": meta["elapsed_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
