#!/usr/bin/env python3
"""CMJ-0C2 Task 3a: score validation inputs with frozen models/calibration (NO validation labels loaded).

Computes detection anomaly score ratios, primary/secondary recovery arm logits, supervised known-corruption
classifier logits, task-probe logits and label-free latent reconstruction metrics. Labels are read only by
the separate analyzer after all scores/logits are frozen.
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
from extract_embeddings import verify_protocol  # noqa: E402
from model import CMJ0BModel  # noqa: E402


def load_source_models(checkpoint_dir: Path, proto: dict, device):
    models = {}
    for seed in C.SEEDS:
        p = Path(checkpoint_dir) / f"source_seed{seed}.pt"
        if C.sha256_file(p) != proto["checkpoint_hashes"][str(seed)]["sha256"]:
            raise RuntimeError("checkpoint hash mismatch")
        m = CMJ0BModel(); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        m = m.to(device); m.eval(); m.requires_grad_(False)
        models[seed] = m
    return models


def gate_scores(model, obs):
    """obs (B,4,128) -> gate scores (B,4)"""
    return torch.stack([g(obs[:, i, :]) for i, g in enumerate(model.fusion.gates)], dim=1)


def full_logits(model, obs):
    scores = gate_scores(model, obs)
    w = torch.softmax(scores, dim=1)
    fused = sum(w[:, i:i + 1] * obs[:, i, :] for i in range(4))
    return model.classifier(fused)


def masked_logits(model, obs, exclude_mi: int):
    scores = gate_scores(model, obs)
    keep = [i for i in range(4) if i != exclude_mi]
    w = torch.softmax(scores[:, keep], dim=1)
    fused = sum(w[:, k:k + 1] * obs[:, keep[k], :] for k in range(len(keep)))
    return model.classifier(fused)


def ridge_predict_batch(obs, p):
    # p: dict of device tensors for one seed/target
    other = None
    mi = p["mi"]
    other = [j for j in range(4) if j != mi]
    ctx = obs[:, other, :].reshape(obs.shape[0], 384)
    xs = (ctx - p["xmean"][None, :]) / (p["xstd"][None, :] + 1e-8)
    ps = xs @ p["W"] + p["b"]
    return ps * p["ystd"][None, :] + p["ymean"][None, :]


def mlp_predict_batch(obs, p, device):
    mi = p["mi"]
    other = [j for j in range(4) if j != mi]
    ctx = obs[:, other, :].reshape(obs.shape[0], 384)
    xs = (ctx - p["xmean"][None, :]) / (p["xstd"][None, :] + 1e-8)
    outs = []
    with torch.no_grad():
        for i in range(0, xs.shape[0], 4096):
            outs.append(p["model"](xs[i:i + 4096]))
    ps = torch.cat(outs, dim=0)
    return ps * p["ystd"][None, :] + p["ymean"][None, :]


def classifier_logits(X, p):
    xs = (X - p["xmean"][None, :]) / (p["xstd"][None, :] + 1e-8)
    outs = []
    with torch.no_grad():
        for i in range(0, xs.shape[0], 4096):
            outs.append(p["model"](xs[i:i + 4096]))
    return torch.cat(outs, dim=0)


def residual_score_batch(y_true, pred, mu, sd):
    z = (y_true - pred - mu[None, :]) / (sd[None, :] + C.RESIDUAL_STD_EPS)
    return torch.sqrt((z * z).mean(dim=1))


def build_quality_stream_ratios(val_q_clean, val_q_corr, qual_cal_t, stream):
    """Return (N,4) quality ratios and (N,36) raw indicators for a validation stream."""
    if stream == "clean":
        ind = val_q_clean.clone()
    else:
        ci = C.CONDITION_INDEX[stream]
        target = C.CONDITION_TARGET[stream]; mi = C.MODALITIES.index(target)
        ind = val_q_clean.clone()
        ind[:, mi, :] = val_q_corr[:, ci, :]
    ratios = []
    for mi, mod in enumerate(C.MODALITIES):
        q = ind[:, mi, :]
        mu = qual_cal_t[mod]["mean"][None, :]; sd = qual_cal_t[mod]["std"][None, :]
        z = (q - mu) / (sd + C.RESIDUAL_STD_EPS)
        sc = torch.sqrt((z * z).mean(dim=1))
        ratios.append(sc / qual_cal_t[mod]["threshold"])
    return torch.stack(ratios, dim=1), ind.reshape(ind.shape[0], 36)


def latent_metrics_for_participants(pred, y, mu_fit, mu_ho, fit_var, offsets):
    """pred,y (N,128) GPU tensors; returns list per validation participant of float metrics."""
    out = []
    n_sub = len(offsets) - 1
    for si in range(n_sub):
        a, b = int(offsets[si]), int(offsets[si + 1])
        yp = y[a:b].double(); pp = pred[a:b].double()
        diff = yp - pp
        sse = float((diff * diff).sum().item())
        n = (b - a)
        mse = sse / float(n * 128)
        rmse = float(np.sqrt(max(mse, 0.0)))
        mae = float(diff.abs().mean().item())
        dot = (yp * pp).sum(dim=1)
        ny = torch.sqrt((yp * yp).sum(dim=1)) + 1e-12
        npd = torch.sqrt((pp * pp).sum(dim=1)) + 1e-12
        cos = float((dot / (ny * npd)).mean().item())
        muf = mu_fit.double()[None, :]; muh = mu_ho.double()[None, :]
        sst_fit = float(((yp - muf) ** 2).sum().item())
        sst_ho = float(((yp - muh) ** 2).sum().item())
        r2_fit = float(1.0 - sse / sst_fit) if sst_fit > C.R2_EPS else 0.0
        r2_ho = float(1.0 - sse / sst_ho) if sst_ho > C.R2_EPS else 0.0
        norm_mse = float(mse / fit_var) if fit_var > C.R2_EPS else 0.0
        out.append({"mse": mse, "rmse": rmse, "mae": mae, "cosine": cos,
                    "r2_fit_source_mean": r2_fit, "r2_heldout_clean_mean": r2_ho, "normalized_mse": norm_mse})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "CMJ_0C2_PROTOCOL_FROZEN.json"))
    ap.add_argument("--private-root", required=True)
    ap.add_argument("--freeze-receipt", default=str(_HERE / "CMJ_0C2_MODEL_FREEZE_RECEIPT.json"))
    ap.add_argument("--checkpoint-dir", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0b/checkpoints")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--public-receipt", default=str(_HERE / "CMJ_0C2_SCORE_FREEZE_RECEIPT.json"))
    ap.add_argument("--private-receipt", default=None)
    args = ap.parse_args()
    t_start = time.time()
    proto_path = Path(args.protocol); proto = json.loads(proto_path.read_text())
    verify_protocol(proto, proto_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("score_validation expects GPU")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    priv = Path(args.private_root).resolve(); feats_dir = priv / "features"; qual_dir = priv / "quality"
    models_dir = priv / "models"; out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    # Verify model freeze receipt and file hashes.
    freeze_path = Path(args.freeze_receipt); freeze = json.loads(freeze_path.read_text())
    if freeze.get("status") != "FROZEN_BEFORE_VALIDATION_SCORING":
        raise RuntimeError("models not frozen before validation scoring")
    if freeze.get("protocol_sha256") != C.sha256_file(proto_path):
        raise RuntimeError("freeze receipt protocol hash mismatch")
    for rel, info in freeze["fitted_models_and_calibration_hashes"].items():
        p = models_dir / rel
        if not p.is_file() or C.sha256_file(p) != info["sha256"]:
            raise RuntimeError(f"frozen model hash mismatch {rel}")
    rm = json.loads((_HERE / "CMJ_0C2_ROLE_MANIFEST.json").read_text())
    val_ids = sorted(rm["validation"])
    ext_meta = json.loads((feats_dir / "extraction_metadata_v1.json").read_text())
    if ext_meta["validation_subject_ids"] != val_ids:
        raise RuntimeError("validation subject order mismatch")
    offsets = np.asarray(ext_meta["validation_offsets"], dtype=np.int64)
    lengths = [int(x) for x in ext_meta["validation_lengths"]]
    n_val = int(offsets[-1])
    if n_val != int(proto["data"]["validation_total_epochs"]):
        raise RuntimeError("validation epoch total mismatch")
    qval = np.load(qual_dir / "validation_quality_features_v1.npz", allow_pickle=False)
    val_q_clean_gpu = torch.from_numpy(qval["clean"].astype(np.float32)).to(device)
    val_q_corr_gpu = torch.from_numpy(qval["corrupted_target"].astype(np.float32)).to(device)
    # Load shared models/calibration.
    ridge_npz_raw = np.load(models_dir / "ridge_predictors.npz", allow_pickle=False)
    ridge_npz = {k: ridge_npz_raw[k] for k in ridge_npz_raw.files}
    src_mean_npz = np.load(models_dir / "source_means.npz", allow_pickle=False)
    cal_npz = np.load(models_dir / "residual_calibration.npz", allow_pickle=False)
    qcal_npz = np.load(models_dir / "quality_calibration.npz", allow_pickle=False)
    qual_cal_t = {}
    for mod in C.MODALITIES:
        qual_cal_t[mod] = {
            "mean": torch.from_numpy(np.asarray(qcal_npz[f"quality_{mod}_mean"], dtype=np.float32)).to(device),
            "std": torch.from_numpy(np.asarray(qcal_npz[f"quality_{mod}_std"], dtype=np.float32)).to(device),
            "threshold": torch.tensor(float(np.asarray(qcal_npz[f"quality_{mod}_threshold"]).item()), dtype=torch.float32, device=device),
        }
    # Quality ratios independent of seed; compute once per stream.
    quality_ratios = {}
    quality_raw_features = {}
    for stream in C.STREAMS:
        qr, qraw = build_quality_stream_ratios(val_q_clean_gpu, val_q_corr_gpu, qual_cal_t, stream)
        quality_ratios[stream] = qr.detach().cpu()
        quality_raw_features[stream] = qraw.detach().cpu()
    source_models = load_source_models(Path(args.checkpoint_dir), proto, device)
    # Output arrays.
    n_arms = len(C.ALL_ARMS); n_streams = len(C.STREAMS); n_seeds = len(C.SEEDS)
    arm_logits = np.zeros((n_arms, n_streams, n_seeds, n_val, 5), dtype=np.float32)
    det_ratios = np.zeros((len(C.DETECTOR_POLICIES), n_seeds, n_streams, n_val, 4), dtype=np.float32)
    supervised_logits = np.zeros((len(C.SUPERVISED_FEATURE_SETS), n_seeds, n_streams, n_val, 9), dtype=np.float32)
    probe_logits = np.zeros((len(C.PROBE_INPUT_TYPES), n_seeds, len(C.MODALITIES), 3, n_val, 5), dtype=np.float32)
    scope_streams = {mod: [0, 1 + C.CONDITION_INDEX[f"{mod}_dropout"], 1 + C.CONDITION_INDEX[f"{mod}_noise"]] for mod in C.MODALITIES}
    arm_idx = {a: i for i, a in enumerate(C.ALL_ARMS)}
    latent_metrics = {}
    parity_max = 0.0
    latent_records_count = 0
    for sd_i, seed in enumerate(C.SEEDS):
        val_emb = np.load(feats_dir / f"validation_embeddings_s{seed}.npz", allow_pickle=False)
        val_clean_gpu = torch.from_numpy(val_emb["clean"].astype(np.float32)).to(device)
        val_corr_gpu = torch.from_numpy(val_emb["corrupted_target"].astype(np.float32)).to(device)
        src_model = source_models[seed]
        # Load predictor/classifier structures for this seed.
        ridge_p = {}
        mlp_p = {}
        mlp_dict = torch.load(models_dir / f"mlp_predictors_s{seed}.pt", map_location="cpu", weights_only=False)
        for mi, mod in enumerate(C.MODALITIES):
            key = f"s{seed}_{mod}"
            ridge_p[mod] = {
                "mi": mi,
                "xmean": torch.from_numpy(ridge_npz[f"{key}_xmean"]).to(device),
                "xstd": torch.from_numpy(ridge_npz[f"{key}_xstd"]).to(device),
                "ymean": torch.from_numpy(ridge_npz[f"{key}_ymean"]).to(device),
                "ystd": torch.from_numpy(ridge_npz[f"{key}_ystd"]).to(device),
                "W": torch.from_numpy(ridge_npz[f"{key}_W"]).to(device),
                "b": torch.from_numpy(ridge_npz[f"{key}_b"]).to(device),
            }
            md = mlp_dict[mod]
            mmod = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Linear(256, 128)).to(device)
            mmod.load_state_dict(md["state_dict"], strict=True); mmod.eval()
            mlp_p[mod] = {
                "mi": mi, "model": mmod,
                "xmean": torch.from_numpy(np.asarray(md["xmean"], dtype=np.float32)).to(device),
                "xstd": torch.from_numpy(np.asarray(md["xstd"], dtype=np.float32)).to(device),
                "ymean": torch.from_numpy(np.asarray(md["ymean"], dtype=np.float32)).to(device),
                "ystd": torch.from_numpy(np.asarray(md["ystd"], dtype=np.float32)).to(device),
            }
        source_mean_t = {mod: torch.from_numpy(np.asarray(src_mean_npz[f"s{seed}_{mod}"], dtype=np.float32)).to(device) for mod in C.MODALITIES}
        fit_var_map = {mod: float(np.asarray(src_mean_npz[f"s{seed}_{mod}_fit_var"]).item()) for mod in C.MODALITIES}
        resid_cal = {}
        for fam in ("ridge", "mlp"):
            resid_cal[fam] = {}
            for mod in C.MODALITIES:
                resid_cal[fam][mod] = {
                    "mean": torch.from_numpy(np.asarray(cal_npz[f"{fam}_s{seed}_{mod}_mean"], dtype=np.float32)).to(device),
                    "std": torch.from_numpy(np.asarray(cal_npz[f"{fam}_s{seed}_{mod}_std"], dtype=np.float32)).to(device),
                    "threshold": torch.tensor(float(np.asarray(cal_npz[f"{fam}_s{seed}_{mod}_threshold"]).item()), dtype=torch.float32, device=device),
                }
        rem_dict = torch.load(models_dir / f"remaining_classifiers_s{seed}.pt", map_location="cpu", weights_only=False)
        rem_models = {}
        for fam in ("linear", "mlp"):
            for mod in C.MODALITIES:
                md = rem_dict[f"{fam}_{mod}"]
                arch = nn.Linear(384, 5) if fam == "linear" else nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Linear(256, 5))
                arch = arch.to(device); arch.load_state_dict(md["state_dict"], strict=True); arch.eval()
                rem_models[(fam, mod)] = {"model": arch,
                                          "xmean": torch.from_numpy(np.asarray(md["xmean"], dtype=np.float32)).to(device),
                                          "xstd": torch.from_numpy(np.asarray(md["xstd"], dtype=np.float32)).to(device)}
        probe_dict = torch.load(models_dir / f"probes_s{seed}.pt", map_location="cpu", weights_only=False)
        probe_models = {}
        for mod in C.MODALITIES:
            md = probe_dict[mod]
            pm = nn.Linear(128, 5).to(device); pm.load_state_dict(md["state_dict"], strict=True); pm.eval()
            probe_models[mod] = {"model": pm,
                                 "xmean": torch.from_numpy(np.asarray(md["xmean"], dtype=np.float32)).to(device),
                                 "xstd": torch.from_numpy(np.asarray(md["xstd"], dtype=np.float32)).to(device)}
        sup_dict = torch.load(models_dir / f"supervised_detectors_s{seed}.pt", map_location="cpu", weights_only=False)
        sup_models = {}
        for fname, dim in (("residual", 4), ("quality", 36)):
            md = sup_dict[fname]
            sm = nn.Linear(dim, 9).to(device); sm.load_state_dict(md["state_dict"], strict=True); sm.eval()
            sup_models[fname] = {"model": sm,
                                 "xmean": torch.from_numpy(np.asarray(md["xmean"], dtype=np.float32)).to(device),
                                 "xstd": torch.from_numpy(np.asarray(md["xstd"], dtype=np.float32)).to(device)}
        # Clean source-only logits and held-out clean means per target.
        with torch.no_grad():
            src_clean_logits = full_logits(src_model, val_clean_gpu)
        mu_ho_map = {mi: val_clean_gpu[:, mi, :].mean(dim=0) for mi in range(4)}
        latent_metrics[str(seed)] = {}
        for st_i, stream in enumerate(C.STREAMS):
            if stream == "clean":
                obs = val_clean_gpu
            else:
                ci = C.CONDITION_INDEX[stream]; target = C.CONDITION_TARGET[stream]; true_mi = C.MODALITIES.index(target)
                obs = val_clean_gpu.clone(); obs[:, true_mi, :] = val_corr_gpu[ci]
            with torch.no_grad():
                src_logits = full_logits(src_model, obs)
            # Candidate arm logits for each possible target modality (N,4,5) per arm type.
            cand = {a: torch.empty((n_val, 4, 5), dtype=torch.float32, device=device) for a in C.GUIDED_ARM_TYPES}
            res_scores_ridge = torch.empty((n_val, 4), dtype=torch.float32, device=device)
            res_scores_mlp = torch.empty((n_val, 4), dtype=torch.float32, device=device)
            latent_metrics[str(seed)][stream] = {}
            # temporal mismatch donor indices for clean validation only
            donor_plus = donor_minus = None
            if stream == "clean":
                donor_plus = torch.from_numpy(C.temporal_mismatch_indices(lengths, +64)).to(device)
                donor_minus = torch.from_numpy(C.temporal_mismatch_indices(lengths, -64)).to(device)
            for mi, mod in enumerate(C.MODALITIES):
                other = [j for j in range(4) if j != mi]
                with torch.no_grad():
                    pred_r = ridge_predict_batch(obs, ridge_p[mod])
                    pred_m = mlp_predict_batch(obs, mlp_p[mod], device)
                    sc_r = residual_score_batch(obs[:, mi, :], pred_r, resid_cal["ridge"][mod]["mean"], resid_cal["ridge"][mod]["std"])
                    sc_m = residual_score_batch(obs[:, mi, :], pred_m, resid_cal["mlp"][mod]["mean"], resid_cal["mlp"][mod]["std"])
                res_scores_ridge[:, mi] = sc_r; res_scores_mlp[:, mi] = sc_m
                # source-mean, masked, predicted replacement, remaining classifiers candidate logits
                obs_mean = obs.clone(); obs_mean[:, mi, :] = source_mean_t[mod][None, :]
                obs_pr = obs.clone(); obs_pr[:, mi, :] = pred_r
                obs_pm = obs.clone(); obs_pm[:, mi, :] = pred_m
                with torch.no_grad():
                    cand["masked_fusion"][:, mi, :] = masked_logits(src_model, obs, mi)
                    cand["mean_imputation"][:, mi, :] = full_logits(src_model, obs_mean)
                    cand["predicted_latent_ridge"][:, mi, :] = full_logits(src_model, obs_pr)
                    cand["predicted_latent_mlp"][:, mi, :] = full_logits(src_model, obs_pm)
                    Xrem = obs[:, other, :].reshape(n_val, 384)
                    cand["remaining_modality_linear"][:, mi, :] = classifier_logits(Xrem, rem_models[("linear", mod)])
                    cand["remaining_modality_mlp"][:, mi, :] = classifier_logits(Xrem, rem_models[("mlp", mod)])
                # latent metrics for all predictors on all streams; temporal mismatch controls clean only
                y = val_clean_gpu[:, mi, :]
                mu_ho = mu_ho_map[mi]; fit_var = fit_var_map[mod]
                latent_metrics[str(seed)][stream][mod] = {}
                for pname, pred in (("ridge", pred_r), ("mlp", pred_m), ("source_mean_control", source_mean_t[mod][None, :].expand(n_val, 128))):
                    latent_metrics[str(seed)][stream][mod][pname] = latent_metrics_for_participants(
                        pred, y, source_mean_t[mod], mu_ho, fit_var, offsets)
                    latent_records_count += 1
                if stream == "clean":
                    ctx_clean = val_clean_gpu[:, other, :].reshape(n_val, 384)
                    for ctrl_name, donor, ptype in (("temporal_mismatch_plus64_ridge", donor_plus, "ridge"),
                                                    ("temporal_mismatch_minus64_ridge", donor_minus, "ridge"),
                                                    ("temporal_mismatch_plus64_mlp", donor_plus, "mlp"),
                                                    ("temporal_mismatch_minus64_mlp", donor_minus, "mlp")):
                        ctx_shift = ctx_clean[donor]
                        with torch.no_grad():
                            if ptype == "ridge":
                                xs = (ctx_shift - ridge_p[mod]["xmean"][None, :]) / (ridge_p[mod]["xstd"][None, :] + 1e-8)
                                ps = xs @ ridge_p[mod]["W"] + ridge_p[mod]["b"]
                                pred_shift = ps * ridge_p[mod]["ystd"][None, :] + ridge_p[mod]["ymean"][None, :]
                            else:
                                xs = (ctx_shift - mlp_p[mod]["xmean"][None, :]) / (mlp_p[mod]["xstd"][None, :] + 1e-8)
                                outs = []
                                for ii in range(0, n_val, 4096):
                                    outs.append(mlp_p[mod]["model"](xs[ii:ii + 4096]))
                                ps = torch.cat(outs, dim=0)
                                pred_shift = ps * mlp_p[mod]["ystd"][None, :] + mlp_p[mod]["ymean"][None, :]
                        latent_metrics[str(seed)][stream][mod][ctrl_name] = latent_metrics_for_participants(
                            pred_shift, y, source_mean_t[mod], mu_ho, fit_var, offsets)
                        latent_records_count += 1
                # Probe logits for scope streams: observed, predicted ridge, predicted mlp
                if st_i in scope_streams[mod]:
                    sc_idx = scope_streams[mod].index(st_i)
                    pm = probe_models[mod]
                    for pti, inp_emb in enumerate((obs[:, mi, :], pred_r, pred_m)):
                        xs = (inp_emb - pm["xmean"][None, :]) / (pm["xstd"][None, :] + 1e-8)
                        with torch.no_grad():
                            pl = pm["model"](xs)
                        probe_logits[pti, sd_i, mi, sc_idx, :, :] = pl.detach().cpu().numpy().astype(np.float32)
            # detection residual ratios
            ratios_r = torch.stack([res_scores_ridge[:, mi] / resid_cal["ridge"][mod]["threshold"]
                                    for mi, mod in enumerate(C.MODALITIES)], dim=1)
            ratios_m = torch.stack([res_scores_mlp[:, mi] / resid_cal["mlp"][mod]["threshold"]
                                    for mi, mod in enumerate(C.MODALITIES)], dim=1)
            det_ratios[0, sd_i, st_i] = ratios_r.detach().cpu().numpy().astype(np.float32)
            det_ratios[1, sd_i, st_i] = ratios_m.detach().cpu().numpy().astype(np.float32)
            det_ratios[2, sd_i, st_i] = quality_ratios[stream].numpy().astype(np.float32)
            # Oracles
            if stream == "clean":
                for aname in C.ORACLE_ARMS:
                    arm_logits[arm_idx[aname], st_i, sd_i] = src_logits.detach().cpu().numpy().astype(np.float32)
            else:
                mi_true = C.CONDITION_MODALITY_INDEX[stream]
                arm_logits[arm_idx["source_only"], st_i, sd_i] = src_logits.detach().cpu().numpy().astype(np.float32)
                mapping_oracle = {
                    "masked_fusion_oracle": "masked_fusion",
                    "mean_imputation_oracle": "mean_imputation",
                    "predicted_latent_ridge_oracle": "predicted_latent_ridge",
                    "predicted_latent_mlp_oracle": "predicted_latent_mlp",
                    "remaining_modality_linear_oracle": "remaining_modality_linear",
                    "remaining_modality_mlp_oracle": "remaining_modality_mlp",
                }
                for aname, atype in mapping_oracle.items():
                    arm_logits[arm_idx[aname], st_i, sd_i] = cand[atype][:, mi_true, :].detach().cpu().numpy().astype(np.float32)
                # clean-latent replacement oracle: replace true modality with clean embedding and compute source logits
                obs_clean_rep = obs.clone(); obs_clean_rep[:, mi_true, :] = val_clean_gpu[:, mi_true, :]
                with torch.no_grad():
                    clean_rep_logits = full_logits(src_model, obs_clean_rep)
                diff = float((clean_rep_logits - src_clean_logits).abs().max().item())
                parity_max = max(parity_max, diff)
                if diff > 1e-6:
                    raise RuntimeError(f"clean-latent oracle parity failed seed={seed} stream={stream} diff={diff}")
                arm_logits[arm_idx["clean_latent_replacement_oracle"], st_i, sd_i] = clean_rep_logits.detach().cpu().numpy().astype(np.float32)
            # Guided policies
            policy_ratios = {"residual_ridge": ratios_r, "residual_mlp": ratios_m, "quality": quality_ratios[stream].to(device)}
            for policy in C.GUIDED_POLICIES:
                rat = policy_ratios[policy]
                max_ratio, pred_mi = rat.max(dim=1)
                trigger = max_ratio > 1.0
                idx_ar = torch.arange(n_val, device=device)
                for atype in C.GUIDED_ARM_TYPES:
                    selected = cand[atype][idx_ar, pred_mi, :]
                    out = torch.where(trigger[:, None], selected, src_logits)
                    arm_logits[arm_idx[f"{atype}_{policy}_guided"], st_i, sd_i] = out.detach().cpu().numpy().astype(np.float32)
            # Supervised detector known-corruption classifier logits
            sup_in_res = torch.from_numpy(res_scores_ridge.detach().cpu().numpy()).to(device)
            sup_models_res = sup_models["residual"]
            xs = (sup_in_res - sup_models_res["xmean"][None, :]) / (sup_models_res["xstd"][None, :] + 1e-8)
            with torch.no_grad():
                sup_logits_res = sup_models_res["model"](xs)
            supervised_logits[0, sd_i, st_i] = sup_logits_res.detach().cpu().numpy().astype(np.float32)
            qfeat = quality_raw_features[stream].to(device)
            sup_models_q = sup_models["quality"]
            xq = (qfeat - sup_models_q["xmean"][None, :]) / (sup_models_q["xstd"][None, :] + 1e-8)
            with torch.no_grad():
                sup_logits_q = sup_models_q["model"](xq)
            supervised_logits[1, sd_i, st_i] = sup_logits_q.detach().cpu().numpy().astype(np.float32)
            del obs, cand, res_scores_ridge, res_scores_mlp
        del val_clean_gpu, val_corr_gpu, mlp_dict, rem_dict, probe_dict, sup_dict
        torch.cuda.empty_cache()
        print(f"[score_validation seed {seed}] elapsed={time.time()-t_start:.1f}s", flush=True)
    # Save outputs private.
    np.savez(out_dir / "validation_arm_logits_v1.npz", logits=arm_logits)
    np.savez(out_dir / "validation_detection_ratios_v1.npz", ratios=det_ratios)
    np.savez(out_dir / "validation_supervised_logits_v1.npz", logits=supervised_logits)
    np.savez(out_dir / "validation_probe_logits_v1.npz", logits=probe_logits)
    (out_dir / "validation_latent_metrics_v1.json").write_text(json.dumps(latent_metrics, indent=2) + "\n")
    meta = {
        "schema": "cmj0c2-validation-score-metadata-v1",
        "status": "SCORES_FROZEN_BEFORE_LABELS",
        "protocol_sha256": C.sha256_file(proto_path),
        "model_freeze_receipt_sha256": C.sha256_file(freeze_path),
        "validation_subject_ids": val_ids,
        "validation_lengths": lengths,
        "validation_offsets": offsets.tolist(),
        "validation_total_epochs": int(n_val),
        "seeds": C.SEEDS,
        "streams": C.STREAMS,
        "arms": C.ALL_ARMS,
        "detector_policies": C.DETECTOR_POLICIES,
        "supervised_feature_sets": C.SUPERVISED_FEATURE_SETS,
        "probe_input_types": C.PROBE_INPUT_TYPES,
        "probe_scope_streams_by_target": scope_streams,
        "probe_scope_stream_names_by_target": {mod: [C.STREAMS[i] for i in scope_streams[mod]] for mod in C.MODALITIES},
        "detection_thresholds": {
            "residual_ridge": {str(seed): {mod: float(np.asarray(cal_npz[f"ridge_s{seed}_{mod}_threshold"]).item()) for mod in C.MODALITIES} for seed in C.SEEDS},
            "residual_mlp": {str(seed): {mod: float(np.asarray(cal_npz[f"mlp_s{seed}_{mod}_threshold"]).item()) for mod in C.MODALITIES} for seed in C.SEEDS},
            "quality": {mod: float(qual_cal_t[mod]["threshold"].item()) for mod in C.MODALITIES},
        },
        "intervention_policy": "target modality = argmax score/threshold ratio (canonical first-occurrence tie); intervene iff max ratio > 1.0 strictly; else Source-Only; identical policy for residual_ridge, residual_mlp, quality; supervised detector is known-corruption classification only",
        "latent_metrics_definition": {
            "r2_fit_source_mean": "1 - SSE/SST with SST against fit-role clean source-mean target vector",
            "r2_heldout_clean_mean": "1 - SSE/SST with SST against global held-out validation clean target mean vector",
            "normalized_mse": "raw MSE divided by fit-role clean target scalar variance",
            "cosine": "mean over epochs of dot(y,pred)/(||y||||pred||+1e-12)",
            "aggregation": "per validation participant; equal participant weighting after seed averaging",
        },
        "latent_records_count": int(latent_records_count),
        "labels_loaded_during_scoring": False,
        "validation_labels_file_opened": False,
        "dev_test_or_sealed_accessed": False,
        "clean_latent_oracle_parity_max_abs": float(parity_max),
        "clean_latent_oracle_parity_tolerance": 1e-6,
        "elapsed_seconds": float(time.time() - t_start),
        "device": torch.cuda.get_device_name(0),
        "gpu_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
    }
    (out_dir / "validation_score_metadata_v1.json").write_text(json.dumps(meta, indent=2) + "\n")
    outputs = {}
    for fname in ("validation_arm_logits_v1.npz", "validation_detection_ratios_v1.npz",
                  "validation_supervised_logits_v1.npz", "validation_probe_logits_v1.npz",
                  "validation_latent_metrics_v1.json", "validation_score_metadata_v1.json"):
        outputs[fname] = {"sha256": C.sha256_file(out_dir / fname), "bytes": int((out_dir / fname).stat().st_size)}
    receipt = {
        "schema": "cmj0c2-score-freeze-receipt-v1",
        "status": "SCORES_FROZEN_BEFORE_LABELS",
        "protocol_sha256": C.sha256_file(proto_path),
        "model_freeze_receipt_sha256": C.sha256_file(freeze_path),
        "labels_loaded_during_scoring": False,
        "validation_labels_file_opened": False,
        "outputs": outputs,
        "shapes": {"arms_logits": list(arm_logits.shape), "detection_ratios": list(det_ratios.shape),
                   "supervised_logits": list(supervised_logits.shape), "probe_logits": list(probe_logits.shape)},
        "clean_latent_oracle_parity_max_abs": float(parity_max),
        "elapsed_seconds": meta["elapsed_seconds"],
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    pub = Path(args.public_receipt); pub.parent.mkdir(parents=True, exist_ok=True)
    pub.write_text(json.dumps(receipt, indent=2) + "\n")
    if args.private_receipt:
        pp = Path(args.private_receipt); pp.parent.mkdir(parents=True, exist_ok=True)
        pp.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"status": receipt["status"], "elapsed_seconds": meta["elapsed_seconds"],
                      "parity_max": parity_max, "outputs": list(outputs)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
