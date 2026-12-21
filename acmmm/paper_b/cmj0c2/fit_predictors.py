#!/usr/bin/env python3
"""CMJ-0C2 Task 2a: fit source-role ridge/MLP predictors, task classifiers/probes and calibration.

Uses only 54/18/18 participant-disjoint source_train roles and source_train labels for supervised
classifiers/probes; never loads validation features or validation labels.
"""
from __future__ import annotations

import argparse
import datetime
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
    role_set = set(role_ids); idx = []
    for i, sid in enumerate(ids):
        if sid in role_set:
            idx.extend(range(int(offsets[i]), int(offsets[i + 1])))
    return np.asarray(idx, dtype=np.int64)


def ensure_finite(name, arr):
    if not np.isfinite(arr).all():
        raise RuntimeError(f"non-finite values in {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "CMJ_0C2_PROTOCOL_FROZEN.json"))
    ap.add_argument("--features-dir", required=True)
    ap.add_argument("--quality-dir", required=True)
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    t_start = time.time()
    proto_path = Path(args.protocol); proto = json.loads(proto_path.read_text())
    verify_protocol(proto, proto_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("fit_predictors expects GPU for MLP/classifier training")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    feats_dir = Path(args.features_dir); qual_dir = Path(args.quality_dir)
    out_dir = Path(args.out_dir); models_dir = out_dir / "models"; models_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_root)
    rm = json.loads((_HERE / "CMJ_0C2_ROLE_MANIFEST.json").read_text())
    src_ids = sorted(rm["fit"] + rm["select"] + rm["calibrate"])
    ext_meta = json.loads((feats_dir / "extraction_metadata_v1.json").read_text())
    if ext_meta["source_train_subject_ids"] != src_ids:
        raise RuntimeError("extraction subject order differs from role manifest")
    offsets = np.asarray(ext_meta["source_train_offsets"], dtype=np.int64)
    lengths = ext_meta["source_train_lengths"]
    n_src = int(offsets[-1])
    if n_src != int(proto["data"]["source_train_total_epochs"]):
        raise RuntimeError("source epoch total mismatch")
    # Source labels only; validation labels/features are never opened here.
    labels = np.concatenate([read_labels(cache_root, "source_train", sid, allow_dev_test_labels=False).astype(np.int64) for sid in src_ids])
    if labels.shape[0] != n_src:
        raise RuntimeError("source label alignment mismatch")
    subject_of_epoch = np.zeros(n_src, dtype=np.int64)
    for i in range(len(src_ids)):
        subject_of_epoch[offsets[i]:offsets[i + 1]] = i
    fit_idx = role_indices(offsets, src_ids, rm["fit"])
    sel_idx = role_indices(offsets, src_ids, rm["select"])
    cal_idx = role_indices(offsets, src_ids, rm["calibrate"])
    if len(fit_idx) + len(sel_idx) + len(cal_idx) != n_src:
        raise RuntimeError("role coverage mismatch")
    fit_subjs = set(int(subject_of_epoch[x]) for x in fit_idx)
    sel_subjs = set(int(subject_of_epoch[x]) for x in sel_idx)
    cal_subjs = set(int(subject_of_epoch[x]) for x in cal_idx)
    assert not (fit_subjs & sel_subjs or fit_subjs & cal_subjs or sel_subjs & cal_subjs)
    # Source clean quality features for calibration (no seed dependence).
    qmeta = json.loads((qual_dir / "quality_metadata_v1.json").read_text())
    if qmeta["source_train_subject_ids"] != src_ids:
        raise RuntimeError("quality source subject order differs")
    q_src = np.load(qual_dir / "source_quality_features_v1.npz", allow_pickle=False)["clean"]  # (N,4,9)
    quality_cal = {}
    for mi, mod in enumerate(C.MODALITIES):
        ind = q_src[cal_idx, mi, :].astype(np.float64)
        mu = ind.mean(axis=0); sd = np.sqrt(((ind - mu) ** 2).mean(axis=0) + 1e-16)
        sc = C.calibration_score(ind, mu, sd)
        th = float(np.quantile(sc, C.THRESHOLD_QUANTILE, method="linear"))
        quality_cal[mod] = {"mean": mu.astype(np.float32), "std": sd.astype(np.float32), "threshold": th,
                            "calibration_score_mean": float(sc.mean()), "calibration_score_p99": th}
    qsave = {}
    for mod, d in quality_cal.items():
        qsave[f"quality_{mod}_mean"] = d["mean"]; qsave[f"quality_{mod}_std"] = d["std"]
        qsave[f"quality_{mod}_threshold"] = np.array(d["threshold"], dtype=np.float64)
    np.savez(models_dir / "quality_calibration.npz", **qsave)
    # Model/selection metadata.
    meta = {
        "schema": "cmj0c2-fit-predictors-metadata-v1", "status": "FIT_PREDICTORS_COMPLETE",
        "protocol_sha256": C.sha256_file(proto_path),
        "role_manifest_sha256": C.sha256_file(_HERE / "CMJ_0C2_ROLE_MANIFEST.json"),
        "seeds": C.SEEDS, "modalities": C.MODALITIES,
        "role_epoch_counts": {"fit": int(len(fit_idx)), "select": int(len(sel_idx)), "calibrate": int(len(cal_idx))},
        "labels_loaded": "source_train_only",
        "validation_features_or_labels_loaded": False,
        "ridge": {}, "mlp": {}, "source_means": {}, "calibration": {}, "probes": {}, "remaining_classifiers": {},
        "quality_calibration": {m: {"threshold": float(quality_cal[m]["threshold"]),
                                    "calibration_score_mean": quality_cal[m]["calibration_score_mean"]} for m in C.MODALITIES},
        "training_protocol": {
            "batch_size": C.BATCH_SIZE, "max_epochs": C.MAX_EPOCHS, "patience": C.PATIENCE,
            "optimizer": "AdamW", "lr": C.TRAIN_LR, "betas": list(C.TRAIN_BETAS), "eps": C.TRAIN_EPS,
            "mlp_predictor_weight_decay": C.MLP_PREDICTOR_WD,
            "classifier_wd_grid": C.CLASSIFIER_WD_GRID,
            "tie_rule": "ridge lambda ties within 1e-12 favor larger lambda; wd grid ties favor larger weight_decay; early-stop epoch ties keep earliest epoch",
        },
    }
    source_means = {}
    cal_stats = {}
    ridge_save = {}
    for seed in C.SEEDS:
        arr = np.load(feats_dir / f"source_train_embeddings_s{seed}.npz", allow_pickle=False)["clean"]  # (N,4,128)
        if arr.shape != (n_src, 4, 128):
            raise RuntimeError("source embeddings shape mismatch")
        if not np.isfinite(arr).all():
            raise RuntimeError("non-finite source embeddings")
        seed_mlp_models = {}
        for mi, mod in enumerate(C.MODALITIES):
            other = [j for j in range(4) if j != mi]
            X_fit = arr[fit_idx][:, other, :].reshape(len(fit_idx), 384).astype(np.float32)
            Y_fit = arr[fit_idx][:, mi, :].astype(np.float32)
            X_sel = arr[sel_idx][:, other, :].reshape(len(sel_idx), 384).astype(np.float32)
            Y_sel = arr[sel_idx][:, mi, :].astype(np.float32)
            X_cal = arr[cal_idx][:, other, :].reshape(len(cal_idx), 384).astype(np.float32)
            Y_cal = arr[cal_idx][:, mi, :].astype(np.float32)
            # Source-mean control (fit role clean target mean)
            mu_target = Y_fit.mean(axis=0, dtype=np.float64).astype(np.float32)
            source_means[f"s{seed}_{mod}"] = mu_target
            fit_var_scalar = float(np.mean(np.var(Y_fit.astype(np.float64), axis=0, ddof=0)))
            source_means[f"s{seed}_{mod}_fit_var"] = np.array(fit_var_scalar, dtype=np.float64)
            # Ridge: fit-only standardization, sklearn Ridge objective, select-role normalized MSE, tie larger lambda.
            xmean, xstd = C.standardize_fit(X_fit); ymean, ystd = C.standardize_fit(Y_fit)
            Xs_fit = std_apply(X_fit, xmean, xstd); Ys_fit = std_apply(Y_fit, ymean, ystd)
            Xs_sel = std_apply(X_sel, xmean, xstd)
            Ys_sel = std_apply(Y_sel, ymean, ystd)
            sel_subj = subject_of_epoch[sel_idx]
            ridge_eval = {}
            # sklearn Ridge objective semantics: center standardized X/Y, minimize ||Yc-XcW||^2 + lam||W||^2, unpenalized intercept.
            Xd = Xs_fit.astype(np.float64); Yd = Ys_fit.astype(np.float64)
            mx = Xd.mean(axis=0); my = Yd.mean(axis=0)
            Xc = Xd - mx; Yc = Yd - my
            XtX = Xc.T @ Xc; XtY = Xc.T @ Yc
            for lam in C.RIDGE_LAMBDAS:
                W = np.linalg.solve(XtX + float(lam) * np.eye(XtX.shape[0]), XtY)
                b = my - mx @ W
                W = W.astype(np.float32); b = b.astype(np.float32)
                pred_sel = C.ridge_predict_standardized(Xs_sel, W, b)
                # normalized MSE in standardized target space = per-dim variance-normalized MSE
                err = ((pred_sel - Ys_sel) ** 2).mean(axis=1)
                pm = float(np.mean([err[sel_subj == s].mean() for s in np.unique(sel_subj)]))
                ridge_eval[lam] = {"select_participant_mean_normalized_mse": pm, "W": W, "b": b}
            best_val = min(v["select_participant_mean_normalized_mse"] for v in ridge_eval.values())
            best_lam = C.select_ridge_lambda({lam: v["select_participant_mean_normalized_mse"] for lam, v in ridge_eval.items()})
            W = ridge_eval[best_lam]["W"]; b = ridge_eval[best_lam]["b"]
            ridge_save[f"s{seed}_{mod}_xmean"] = xmean; ridge_save[f"s{seed}_{mod}_xstd"] = xstd
            ridge_save[f"s{seed}_{mod}_ymean"] = ymean; ridge_save[f"s{seed}_{mod}_ystd"] = ystd
            ridge_save[f"s{seed}_{mod}_W"] = W; ridge_save[f"s{seed}_{mod}_b"] = b
            meta["ridge"][f"{seed}:{mod}"] = {
                "selected_lambda": float(best_lam), "best_select_metric": float(best_val),
                "selection": {str(lam): float(v["select_participant_mean_normalized_mse"]) for lam, v in ridge_eval.items()},
                "tie_rule": "ties within 1e-12 favor larger lambda",
            }
            # MLP predictor
            mlp_hist = T.train_regressor_mlp(Xs_fit, Ys_fit, Xs_sel, Ys_sel, sel_subj, seed=seed,
                                             tag=100 + mi, device=device, in_dim=384, out_dim=128, hidden_dim=256)
            seed_mlp_models[mod] = {
                "state_dict": mlp_hist["state_dict"], "xmean": xmean, "xstd": xstd, "ymean": ymean, "ystd": ystd,
                "best_epoch": mlp_hist["best_epoch"], "best_select_metric": mlp_hist["best_select_metric"],
                "history": mlp_hist["history"],
            }
            meta["mlp"][f"{seed}:{mod}"] = {"best_epoch": int(mlp_hist["best_epoch"]),
                                            "best_select_metric": float(mlp_hist["best_select_metric"]),
                                            "best_select_metric_name": "participant_mean_normalized_mse_standardized_targets_lower_is_better"}
            # Calibration residual stats on calibrate role for ridge and MLP clean predictions.
            for fam in ("ridge", "mlp"):
                if fam == "ridge":
                    pred_cal_std = C.ridge_predict_standardized(std_apply(X_cal, xmean, xstd), W, b)
                    pred_cal = pred_cal_std * ystd[None, :] + ymean[None, :]
                else:
                    torch.manual_seed(seed); m = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Linear(256, 128)).to(device)
                    m.load_state_dict(mlp_hist["state_dict"], strict=True); m.eval()
                    Xc = torch.from_numpy(std_apply(X_cal, xmean, xstd)).to(device)
                    preds = []
                    with torch.no_grad():
                        for i in range(0, Xc.shape[0], 1024):
                            preds.append(m(Xc[i:i + 1024]).cpu())
                    pred_cal_std = torch.cat(preds, dim=0).numpy().astype(np.float32)
                    pred_cal = pred_cal_std * ystd[None, :] + ymean[None, :]
                resid = Y_cal - pred_cal
                rmu = resid.mean(axis=0, dtype=np.float64).astype(np.float32)
                rsd = np.sqrt(((resid.astype(np.float64) - rmu.astype(np.float64)) ** 2).mean(axis=0) + 1e-16).astype(np.float32)
                sc = C.calibration_score(resid, rmu, rsd)
                th = float(np.quantile(sc, C.THRESHOLD_QUANTILE, method="linear"))
                cal_stats[f"{fam}_s{seed}_{mod}_mean"] = rmu
                cal_stats[f"{fam}_s{seed}_{mod}_std"] = rsd
                cal_stats[f"{fam}_s{seed}_{mod}_threshold"] = np.array(th, dtype=np.float64)
                meta["calibration"][f"{fam}:{seed}:{mod}"] = {
                    "threshold": th, "calibration_score_mean": float(sc.mean()),
                    "calibration_score_std": float(sc.std()), "n_calibration_epochs": int(resid.shape[0]),
                    "statistic": "calibrate-role clean residual per-dim mean/population std; score=RMS standardized residual; threshold=linear p99",
                }
            print(f"[fit predictors seed {seed} target {mod}] elapsed={time.time()-t_start:.1f}s", flush=True)
        torch.save(seed_mlp_models, models_dir / f"mlp_predictors_s{seed}.pt")
        # Probes and remaining-modality classifiers (source labels fit role; selection on select role).
        probe_seed = {}
        rem_seed = {}
        for mi, mod in enumerate(C.MODALITIES):
            other = [j for j in range(4) if j != mi]
            # Probe on clean target embedding 128-d.
            Xp_fit_raw = arr[fit_idx][:, mi, :].astype(np.float32)
            Xp_sel_raw = arr[sel_idx][:, mi, :].astype(np.float32)
            pmu, psd = C.standardize_fit(Xp_fit_raw)
            Xp_fit = std_apply(Xp_fit_raw, pmu, psd); Xp_sel = std_apply(Xp_sel_raw, pmu, psd)
            probe_res = T.train_classifier_protocol(
                Xp_fit, labels[fit_idx], Xp_sel, labels[sel_idx], subject_of_epoch[sel_idx],
                lambda: nn.Linear(128, 5), C.CLASSIFIER_WD_GRID, seed=seed, tag=300 + mi, device=device)
            probe_seed[mod] = {"state_dict": probe_res["state_dict"], "xmean": pmu, "xstd": psd,
                               "best_epoch": probe_res["best_epoch"], "best_select_metric": probe_res["best_select_metric"],
                               "selected_weight_decay": probe_res["selected_weight_decay"],
                               "candidate_results": probe_res["candidate_results"]}
            meta["probes"][f"{seed}:{mod}"] = {"best_epoch": probe_res["best_epoch"],
                                               "best_select_metric": probe_res["best_select_metric"],
                                               "selected_weight_decay": probe_res["selected_weight_decay"],
                                               "weight_decay_grid": C.CLASSIFIER_WD_GRID}
            # Remaining-modality classifiers linear & 384->256->5 ReLU MLP; identical protocol.
            Xr_fit_raw = arr[fit_idx][:, other, :].reshape(len(fit_idx), 384).astype(np.float32)
            Xr_sel_raw = arr[sel_idx][:, other, :].reshape(len(sel_idx), 384).astype(np.float32)
            rmu, rsd = C.standardize_fit(Xr_fit_raw)
            Xr_fit = std_apply(Xr_fit_raw, rmu, rsd); Xr_sel = std_apply(Xr_sel_raw, rmu, rsd)
            for fam, factory in (
                ("linear", lambda: nn.Linear(384, 5)),
                ("mlp", lambda: nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Linear(256, 5))),
            ):
                res = T.train_classifier_protocol(
                    Xr_fit, labels[fit_idx], Xr_sel, labels[sel_idx], subject_of_epoch[sel_idx],
                    factory, C.CLASSIFIER_WD_GRID, seed=seed, tag=400 + mi * 2 + (0 if fam == "linear" else 1), device=device)
                key = f"{seed}:{fam}:{mod}"
                rem_seed[f"{fam}_{mod}"] = {"state_dict": res["state_dict"], "xmean": rmu, "xstd": rsd,
                                            "best_epoch": res["best_epoch"], "best_select_metric": res["best_select_metric"],
                                            "selected_weight_decay": res["selected_weight_decay"],
                                            "candidate_results": res["candidate_results"]}
                meta["remaining_classifiers"][key] = {
                    "architecture": "Linear(384,5)" if fam == "linear" else "Linear(384,256)->ReLU->Linear(256,5)",
                    "best_epoch": res["best_epoch"], "best_select_metric": res["best_select_metric"],
                    "selected_weight_decay": res["selected_weight_decay"],
                    "weight_decay_grid": C.CLASSIFIER_WD_GRID, "target_excluded": mod,
                    "training_selection_protocol_identical_across_linear_mlp": True,
                }
            print(f"[fit probes/remaining seed {seed} excluded {mod}] elapsed={time.time()-t_start:.1f}s", flush=True)
        torch.save(probe_seed, models_dir / f"probes_s{seed}.pt")
        torch.save(rem_seed, models_dir / f"remaining_classifiers_s{seed}.pt")
        del arr
        torch.cuda.empty_cache()
    np.savez(models_dir / "ridge_predictors.npz", **ridge_save)
    np.savez(models_dir / "source_means.npz", **source_means)
    np.savez(models_dir / "residual_calibration.npz", **cal_stats)
    meta["source_means_count"] = len(source_means)
    meta["calibration_count"] = len(cal_stats)
    meta["elapsed_seconds"] = float(time.time() - t_start)
    meta["device"] = torch.cuda.get_device_name(0)
    meta["gpu_max_memory_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
    meta["model_file_hashes_pending_freeze"] = sorted(str(p.relative_to(out_dir)) for p in models_dir.rglob("*") if p.is_file())
    (out_dir / "fit_predictors_metadata_v1.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"status": "FIT_PREDICTORS_COMPLETE", "elapsed_seconds": meta["elapsed_seconds"],
                      "models_dir": str(models_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
