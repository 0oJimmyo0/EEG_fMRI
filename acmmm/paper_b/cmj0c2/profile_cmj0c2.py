#!/usr/bin/env python3
"""Profile entire amended CMJ-0C2 workload on synthetic tensors (no real data/labels; GPU job)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_CMJ0B = _HERE.parent / "cmj0b"
for _p in (str(_CMJ0B), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cmj0c2_common as C  # noqa: E402
from model import CMJ0BModel  # noqa: E402


def time_cuda(fn, repeats=3):
    fn(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / float(repeats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--source-epochs", type=int, default=80698)
    ap.add_argument("--validation-epochs", type=int, default=18242)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("profile expects GPU")
    device = torch.device("cuda")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    batch = C.BATCH_SIZE
    n_seeds = len(C.SEEDS)
    n_src = int(args.source_epochs); n_val = int(args.validation_epochs)
    model = CMJ0BModel().to(device).eval()
    x = torch.randn(batch, 8, 3000, device=device)
    with torch.no_grad():
        t_full_batch = time_cuda(lambda: model(*model.split_inputs(x)), repeats=3)
    # Branch forward times for corrupted target-only extraction (EEG/EOG/EMG/ECG).
    branch_t = {}
    with torch.no_grad():
        for mod in C.MODALITIES:
            s, e = C.MODALITY_SLICES[mod]
            xb = x[:, s:e, :].contiguous()
            branch_t[mod] = time_cuda(lambda xb=xb, mod=mod: model.encoders[mod](xb), repeats=3)
    # Quality indicator timing (one modality batch).
    xq = x[:, 0:4, :].contiguous()
    t_quality_batch = time_cuda(lambda: C.quality_indicators_torch(xq), repeats=3)
    # Extraction estimates including conservative 1.35 overhead for HDF5 I/O/assembly.
    ov = 1.35
    clean_batches_per_seed = math.ceil(n_src / batch) + math.ceil(n_val / batch)
    t_extract_clean = clean_batches_per_seed * t_full_batch * n_seeds * ov
    t_val_corr = 0.0; t_src_sup = 0.0
    for mod in C.MODALITIES:
        nb_val = math.ceil(n_val / batch); nb_src = math.ceil(n_src / batch)
        t_val_corr += 2 * nb_val * branch_t[mod] * n_seeds * ov
        t_src_sup += 2 * nb_src * branch_t[mod] * n_seeds * ov
    # residual score computation overhead for source supervised stream features (linear/gating/clamp) ~ conservatively 35% of branch extraction
    t_src_sup *= 1.35
    # quality extraction across source/validation clean+corrupt target modality passes (12 modality passes per split)
    t_quality = (12 * (math.ceil(n_src / batch) + math.ceil(n_val / batch)) * t_quality_batch) * 1.35
    # MLP predictor training (12 models, worst-case 30 epochs, fit ~54/90 of source epochs, select 18/90)
    fit_epochs = int(round(n_src * 54.0 / 90.0)); sel_epochs = int(round(n_src * 18.0 / 90.0))
    fit_batches = math.ceil(fit_epochs / batch); sel_batches = math.ceil(sel_epochs / batch)
    Xf = torch.randn(fit_epochs, 384, device=device); Yf = torch.randn(fit_epochs, 128, device=device)
    Xs = torch.randn(sel_epochs, 384, device=device); Ys = torch.randn(sel_epochs, 128, device=device)
    def mlp_step():
        m = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Linear(256, 128)).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)
        def one():
            # one batch step
            xb = Xf[:batch]; yb = Yf[:batch]
            out = m(xb); loss = F.mse_loss(out, yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        return one
    one_step = mlp_step()
    t_mlp_pred_step = time_cuda(one_step, repeats=3)
    m_pred = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Linear(256, 128)).to(device).eval()
    with torch.no_grad():
        t_mlp_pred_eval_batch = time_cuda(lambda: m_pred(Xs[:batch]), repeats=3)
    # Estimate one batch step including full 190-batch epoch (we time one fixed batch; fine per step)
    t_pred_train = 12 * C.MAX_EPOCHS * (fit_batches * t_mlp_pred_step + sel_batches * t_mlp_pred_eval_batch)
    # Remaining modality classifiers: 12 linear + 12 MLP, wd grid 2, max 30 epochs
    m_cls_mlp = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Linear(256, 5)).to(device)
    optc = torch.optim.AdamW(m_cls_mlp.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)
    yc = torch.randint(0, 5, (batch,), device=device)
    def cls_step_fn(m, opt):
        def one():
            out = m(Xf[:batch]); loss = F.cross_entropy(out, yc)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        return one
    t_cls_mlp_step = time_cuda(cls_step_fn(m_cls_mlp, optc), repeats=3)
    m_cls_lin = nn.Linear(384, 5).to(device); optl = torch.optim.AdamW(m_cls_lin.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)
    t_cls_lin_step = time_cuda(cls_step_fn(m_cls_lin, optl), repeats=3)
    with torch.no_grad():
        t_cls_eval_batch = time_cuda(lambda: m_cls_lin(Xs[:batch]), repeats=3)
    t_remaining = (12 * C.MAX_EPOCHS * len(C.CLASSIFIER_WD_GRID) *
                   (fit_batches * (t_cls_mlp_step + t_cls_lin_step) + 2 * sel_batches * t_cls_eval_batch))
    # Probes linear 128->5: 12 models x 2 wd
    Xp = torch.randn(fit_epochs, 128, device=device); Xsp = torch.randn(sel_epochs, 128, device=device)
    m_probe = nn.Linear(128, 5).to(device); optp = torch.optim.AdamW(m_probe.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)
    def probe_step():
        out = m_probe(Xp[:batch]); loss = F.cross_entropy(out, yc)
        optp.zero_grad(set_to_none=True); loss.backward(); optp.step()
    t_probe_step = time_cuda(probe_step, repeats=3)
    t_probes = 12 * C.MAX_EPOCHS * len(C.CLASSIFIER_WD_GRID) * (fit_batches * t_probe_step + sel_batches * 0.5 * t_cls_eval_batch)
    # Secondary supervised logistic detectors: 2 feature sets x3 seeds x3 wd, samples fit_epochs*9, select*9
    sup_fit = fit_epochs * 9; sup_sel = sel_epochs * 9
    Xsf = torch.randn(sup_fit, 36, device=device); Xss = torch.randn(sup_sel, 36, device=device)
    ysf = torch.randint(0, 9, (sup_fit,), device=device)
    m_sup = nn.Linear(36, 9).to(device); opts = torch.optim.AdamW(m_sup.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)
    def sup_step():
        idx = torch.arange(batch, device=device)
        out = m_sup(Xsf[idx]); loss = F.cross_entropy(out, ysf[idx])
        opts.zero_grad(set_to_none=True); loss.backward(); opts.step()
    t_sup_step = time_cuda(sup_step, repeats=3)
    with torch.no_grad():
        t_sup_eval = time_cuda(lambda: m_sup(Xss[:batch]), repeats=3)
    sup_fit_batches = math.ceil(sup_fit / batch); sup_sel_batches = math.ceil(sup_sel / batch)
    t_sup_det = 2 * n_seeds * len(C.DETECTOR_WD_GRID) * C.MAX_EPOCHS * (
        sup_fit_batches * t_sup_step + sup_sel_batches * t_sup_eval)
    # Validation scoring compute estimate: MLP predictor forward over validation epochs 9 streams x4 targets x3 seeds, plus mismatch controls; add factors.
    nv_batches = math.ceil(n_val / batch)
    with torch.no_grad():
        t_mlp_val_batch = time_cuda(lambda: m_pred(Xs[:min(batch, sel_epochs)]), repeats=3)
    t_scoring = (3 * 9 * 4 * nv_batches * t_mlp_val_batch * 1.8) + (12 * C.MAX_EPOCHS * 0)  # existing predictors inference
    # Add recovered/mismatch/probe/supervised linear ops conservatively 2x predictor-inference estimate
    t_scoring = t_scoring * 3.0
    # Ridge fitting CPU/Wall estimate (optimized XtX once): approximate conservative 20 seconds total
    t_ridge = 20.0
    total_gpu_s = t_extract_clean + t_val_corr + t_src_sup + t_quality + t_pred_train + t_remaining + t_probes + t_sup_det + t_scoring + t_ridge
    # Storage projection (bytes).
    base_features = (3 * (n_src * 4 * 128 + n_val * 4 * 128 + 8 * n_val * 128) * 4)
    quality_compact = ((n_src * (4 + 8) + n_val * (4 + 8)) * 9 * 4)
    source_residual = 3 * 9 * n_src * 4 * 4
    models_est = 30 * 1000 * 1000 // 1000 * 1000  # 30 MB conservative
    validation_arm_logits = len(C.ALL_ARMS) * 9 * 3 * n_val * 5 * 4
    validation_det_ratios = 3 * 3 * 9 * n_val * 4 * 4
    validation_supervised = 2 * 3 * 9 * n_val * 9 * 4
    validation_probe = 3 * 3 * 4 * 3 * n_val * 5 * 4
    latent_metrics_json = 3 * 1000 * 1000
    analysis_private_json = 10 * 1000 * 1000
    public_reports_receipts_est = 10 * 1000 * 1000
    storage_projected = int(1.20 * (base_features + quality_compact + source_residual + models_est +
                                     validation_arm_logits + validation_det_ratios + validation_supervised +
                                     validation_probe + latent_metrics_json + analysis_private_json + public_reports_receipts_est))
    gpu_hours = total_gpu_s / 3600.0
    cpu_hours_est = max(1.5, gpu_hours * 2.0)  # conservative guestimate including CPU analysis/test/freeze overhead
    caps = {"aggregate_gpu_hours_max": 2.0, "cpu_core_hours_max": 8.0, "storage_bytes_max": 2000000000}
    projected = {"gpu_hours": gpu_hours, "cpu_core_hours": cpu_hours_est, "storage_bytes": storage_projected}
    cap_key = {"gpu_hours": "aggregate_gpu_hours_max", "cpu_core_hours": "cpu_core_hours_max", "storage_bytes": "storage_bytes_max"}
    pass80 = all(projected[k] <= 0.80 * caps[cap_key[k]] for k in ("gpu_hours", "cpu_core_hours", "storage_bytes"))
    out = {
        "schema": "cmj0c2-amended-workload-profile-v1",
        "device": torch.cuda.get_device_name(0),
        "batch_size": batch, "source_epochs": n_src, "validation_epochs": n_val,
        "timing_seconds": {
            "full_model_forward_batch": t_full_batch, "branch_forward_batch": branch_t,
            "quality_indicator_batch": t_quality_batch, "mlp_predictor_train_step_batch": t_mlp_pred_step,
            "mlp_predictor_eval_batch": t_mlp_pred_eval_batch, "remaining_mlp_step": t_cls_mlp_step,
            "remaining_linear_step": t_cls_lin_step, "probe_step": t_probe_step, "supervised_detector_step": t_sup_step,
        },
        "estimated_seconds_by_component": {
            "clean_embedding_extraction": t_extract_clean,
            "validation_corrupted_target_extraction": t_val_corr,
            "source_supervised_corruption_features_including_branch_streaming": t_src_sup,
            "quality_indicator_extraction": t_quality,
            "mlp_predictor_training_selection": t_pred_train,
            "remaining_modality_linear_mlp_classifiers": t_remaining,
            "task_probes": t_probes,
            "seconds_supervised_logistic_detector": t_sup_det,
            "validation_scoring_estimated": t_scoring,
            "ridge_fit_estimated_seconds": t_ridge,
            "total_seconds": total_gpu_s,
        },
        "projected": projected,
        "caps": caps,
        "projected_fraction_of_caps": {k: projected[k] / caps[cap_key[k]] for k in ("gpu_hours", "cpu_core_hours", "storage_bytes")},
        "within_80pct_all_caps": bool(pass80),
        "storage_components_bytes": {
            "base_embeddings": base_features, "quality_compact": quality_compact, "source_residual_features": source_residual,
            "models_estimate": models_est, "validation_arm_logits": validation_arm_logits,
            "validation_detection_ratios": validation_det_ratios, "validation_supervised_logits": validation_supervised,
            "validation_probe_logits": validation_probe, "latent_metrics_json": latent_metrics_json,
            "analysis_private_json_est": analysis_private_json, "public_reports_receipts_est": public_reports_receipts_est,
            "projected_with_20pct_overhead": storage_projected,
        },
        "notes": [
            "Synthetic-tensor profiling only; no real-data extraction, no labels, no scoring.",
            "Worst-case max 30 epochs for all MLP/classifier/detector training; early stopping may reduce actual use.",
            "Includes source supervised corruption feature extraction as streaming target-branch forward passes (no dense source corrupted embeddings persisted).",
            "Storage projection includes all planned persisted feature/logit/analysis artifacts with 20% overhead; profile first rule: stop if projected exceeds 80% of any cap.",
        ],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"projected": projected, "caps": caps, "within_80pct": pass80,
                      "projected_fraction": out["projected_fraction_of_caps"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
