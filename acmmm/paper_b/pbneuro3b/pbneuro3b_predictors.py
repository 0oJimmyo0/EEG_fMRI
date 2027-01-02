#!/usr/bin/env python3
"""PB-NEURO-3B Stages 1-3: causal latent prediction, innovation features, and paired relative geometry."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import pbneuro3b_common as C  # noqa: E402
import pbneuro2c_common as P2C  # noqa: E402
import pbneuro2b_common as P2B  # noqa: E402
import pbneuro1b_common as B1  # noqa: E402
import pbneuro1a_common as A1  # noqa: E402


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _train_neural_predictor(
    device: torch.device,
    arch: str,
    hz_tr: np.ndarray,
    ha_tr: np.ndarray,
    y_tr: np.ndarray,
    mask_tr: np.ndarray,
    hz_va: np.ndarray,
    ha_va: np.ndarray,
    y_va: np.ndarray,
    mask_va: np.ndarray,
    seed: int,
    max_epochs: int = 15,
):
    """Train P3 or P4 causal GRU predictor using normalized SmoothL1 loss on stop-gradient targets."""
    bs = int(C.PRED_TRAIN_CFG["batch_size"])
    beta = float(C.PRED_TRAIN_CFG["beta"])
    torch.manual_seed(int(seed))
    if arch == "P3_mod_gru":
        model = C.ModalityCausalGRU().to(device)
        assert B1.param_count_module(model) == C.P3_PARAM_COUNT
    elif arch == "P4_shared_gru":
        model = C.SharedMultimodalCausalGRU().to(device)
        assert B1.param_count_module(model) == C.P4_PARAM_COUNT
    else:
        raise ValueError(f"unknown arch {arch}")

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(C.PRED_TRAIN_CFG["lr"]),
        betas=tuple(C.PRED_TRAIN_CFG["betas"]),
        eps=float(C.PRED_TRAIN_CFG["eps"]),
        weight_decay=float(C.PRED_TRAIN_CFG["weight_decay"]),
    )

    # Keep only rows with at least one valid modality for training speed
    tr_idx = np.where(np.any(mask_tr > 0.5, axis=1))[0]
    va_idx = np.where(np.any(mask_va > 0.5, axis=1))[0]

    hz_tr_t = torch.from_numpy(hz_tr[tr_idx]).to(device)
    ha_tr_t = torch.from_numpy(ha_tr[tr_idx]).to(device)
    y_tr_t = torch.from_numpy(y_tr[tr_idx]).to(device).detach()
    m_tr_t = torch.from_numpy(mask_tr[tr_idx].astype(np.float32)).to(device)

    hz_va_t = torch.from_numpy(hz_va[va_idx]).to(device)
    ha_va_t = torch.from_numpy(ha_va[va_idx]).to(device)
    y_va_t = torch.from_numpy(y_va[va_idx]).to(device).detach()
    m_va_t = torch.from_numpy(mask_va[va_idx].astype(np.float32)).to(device)

    n_tr = len(tr_idx)
    n_va = len(va_idx)
    best_loss = 1e9
    best_ep = 1
    best_st = None

    for ep in range(1, max_epochs + 1):
        rng = np.random.Generator(np.random.PCG64(int(seed) * 1000 + ep))
        perm = torch.from_numpy(rng.permutation(n_tr).astype(np.int64)).to(device)
        model.train()
        for start in range(0, n_tr, bs):
            ii = perm[start:start + bs]
            pred = model(hz_tr_t[ii], ha_tr_t[ii])
            el = F.smooth_l1_loss(pred, y_tr_t[ii], beta=beta, reduction="none")  # (B, 4, 128)
            w = m_tr_t[ii].unsqueeze(-1)
            loss = (el * w).sum() / (w.sum() * C.EMB_DIM).clamp(min=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            v_sum = 0.0
            v_den = 0.0
            for start in range(0, n_va, 1024):
                sl = slice(start, start + 1024)
                vp = model(hz_va_t[sl], ha_va_t[sl])
                vel = F.smooth_l1_loss(vp, y_va_t[sl], beta=beta, reduction="none")
                vw = m_va_t[sl].unsqueeze(-1)
                v_sum += float((vel * vw).sum().item())
                v_den += float((vw.sum() * C.EMB_DIM).item())
            v_loss = v_sum / max(v_den, 1.0)
        if v_loss < best_loss:
            best_loss = v_loss
            best_ep = ep
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st, strict=True)
    model.eval()
    return model, int(best_ep), float(best_loss)


def _predict_neural(device: torch.device, model, hz: np.ndarray, ha: np.ndarray, bs: int = 1024) -> np.ndarray:
    N = hz.shape[0]
    out = np.zeros((N, C.NUM_MODS, C.EMB_DIM), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for s in range(0, N, bs):
            hzt = torch.from_numpy(hz[s:s + bs]).to(device)
            hat = torch.from_numpy(ha[s:s + bs]).to(device)
            out[s:s + bs] = model(hzt, hat).detach().cpu().numpy().astype(np.float32)
    return out


def _fit_eval_ridge(
    hz_tr: np.ndarray,
    ha_tr: np.ndarray,
    y_tr: np.ndarray,
    m_tr: np.ndarray,
    hz_va: np.ndarray,
    ha_va: np.ndarray,
    y_va: np.ndarray,
    m_va: np.ndarray,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[float]]:
    """Fit per-modality Ridge autoregression with inner/val alpha selection."""
    N_tr, K, _, D = hz_tr.shape
    models = []
    alphas = []
    for m in range(C.NUM_MODS):
        ok_tr = m_tr[:, m].astype(bool)
        ok_va = m_va[:, m].astype(bool)
        Xtr = np.concatenate([hz_tr[ok_tr, :, m, :].reshape(-1, K * D), ha_tr[ok_tr, :, m]], axis=1)
        Ytr = y_tr[ok_tr, m, :]
        Xva = np.concatenate([hz_va[ok_va, :, m, :].reshape(-1, K * D), ha_va[ok_va, :, m]], axis=1)
        Yva = y_va[ok_va, m, :]
        # Precompute centered Gram for fast alpha sweep
        Xf = Xtr.astype(np.float64)
        Yf = Ytr.astype(np.float64)
        xm = Xf.mean(axis=0)
        ym = Yf.mean(axis=0)
        Xc = Xf - xm
        Yc = Yf - ym
        G = Xc.T @ Xc
        B = Xc.T @ Yc
        d = G.shape[0]
        diag = np.arange(d)
        best_mse = 1e18
        best_a = C.RIDGE_ALPHAS[0]
        best_wb = None
        for a in C.RIDGE_ALPHAS:
            A = G.copy()
            A[diag, diag] += float(a)
            W = np.linalg.solve(A, B)
            b = ym - xm @ W
            pred = Xva.astype(np.float64) @ W + b[None, :]
            mse = float(np.mean((pred - Yva.astype(np.float64)) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_a = float(a)
                best_wb = (W.astype(np.float32), b.astype(np.float32))
        models.append(best_wb)
        alphas.append(best_a)
    return models, alphas


def _eval_ridge_all(models, hz: np.ndarray, ha: np.ndarray) -> np.ndarray:
    N, K, _, D = hz.shape
    out = np.zeros((N, C.NUM_MODS, D), dtype=np.float32)
    for m in range(C.NUM_MODS):
        W, b = models[m]
        X = np.concatenate([hz[:, :, m, :].reshape(N, K * D), ha[:, :, m]], axis=1)
        out[:, m, :] = C.eval_ridge_mod(X, W, b)
    return out


def _eval_pred_metrics(
    z: np.ndarray,
    zhat: np.ndarray,
    mask: np.ndarray,
    mse_p0: list[float],
    mse_p2: list[float],
    labels: np.ndarray | None = None,
    onsets: np.ndarray | None = None,
    offsets: np.ndarray | None = None,
    common_mask: np.ndarray | None = None,
) -> dict:
    """Per-modality MSE, cosine, skill vs P0/P2, variance, effective rank + strata."""
    out = {"per_mod": {}, "mean": {}}
    mses, coss, sk_p0, sk_p2, er_p, er_t, vr = [], [], [], [], [], [], []
    trans = stable = None
    if labels is not None and onsets is not None and offsets is not None:
        trans, stable, _ = P2B.epoch_stability_masks(labels, onsets, offsets)

    for m, mname in enumerate(C.MODALITIES):
        ok = mask[:, m].astype(bool)
        zm = z[ok, m, :].astype(np.float64)
        pm = zhat[ok, m, :].astype(np.float64)
        mse = float(np.mean((zm - pm) ** 2))
        cs = float(np.mean(C.cosine_rows(zm.astype(np.float32), pm.astype(np.float32))))
        vp = float(np.mean(np.var(pm, axis=0)))
        vt = float(np.mean(np.var(zm, axis=0)))
        vrat = vp / max(vt, 1e-12)
        ep = C.effective_rank(pm)
        et = C.effective_rank(zm)
        s0 = 1.0 - mse / max(mse_p0[m], 1e-12)
        s2 = 1.0 - mse / max(mse_p2[m], 1e-12)
        entry = {
            "n": int(np.sum(ok)),
            "mse": mse,
            "cosine": cs,
            "skill_vs_p0": s0,
            "skill_vs_p2": s2,
            "var_pred": vp,
            "var_target": vt,
            "var_ratio": vrat,
            "eff_rank_pred": ep,
            "eff_rank_target": et,
        }
        if trans is not None:
            for sname, sm in (("stable", stable), ("transition", trans)):
                sk = ok & sm
                if np.any(sk):
                    entry[f"mse_{sname}"] = float(np.mean((z[sk, m, :] - zhat[sk, m, :]) ** 2))
                    entry[f"cos_{sname}"] = float(np.mean(C.cosine_rows(z[sk, m, :], zhat[sk, m, :])))
                    entry[f"n_{sname}"] = int(np.sum(sk))
        if common_mask is not None:
            ck = ok & common_mask
            if np.any(ck):
                entry["mse_common"] = float(np.mean((z[ck, m, :] - zhat[ck, m, :]) ** 2))
                entry["cos_common"] = float(np.mean(C.cosine_rows(z[ck, m, :], zhat[ck, m, :])))
                entry["n_common"] = int(np.sum(ck))
        out["per_mod"][mname] = entry
        mses.append(mse); coss.append(cs); sk_p0.append(s0); sk_p2.append(s2)
        er_p.append(ep); er_t.append(et); vr.append(vrat)

    out["mean"] = {
        "mse": float(np.mean(mses)),
        "cosine": float(np.mean(coss)),
        "skill_vs_p0": float(np.mean(sk_p0)),
        "skill_vs_p2": float(np.mean(sk_p2)),
        "var_ratio": float(np.mean(vr)),
        "eff_rank_pred": float(np.mean(er_p)),
        "eff_rank_target": float(np.mean(er_t)),
    }
    return out


def _stage_pair_diagnostics(
    z: np.ndarray,
    zhat: np.ndarray,
    mask: np.ndarray,
    labels: np.ndarray,
    offsets: np.ndarray,
    disc_mod: np.ndarray,
) -> dict:
    """Mean residual MSE and cosine across 25 (prev_stage -> curr_stage) pairs."""
    pairs = {}
    disc_b = np.asarray(disc_mod, dtype=bool)
    for si in range(len(offsets) - 1):
        s, e = int(offsets[si]), int(offsets[si + 1])
        for t in range(s + 1, e):
            if np.any(disc_b[t]) or not np.all(mask[t]):
                continue
            key = f"{C.STAGE_CODES[int(labels[t - 1])]}->{C.STAGE_CODES[int(labels[t])]}"
            mse = float(np.mean((z[t] - zhat[t]) ** 2))
            if key not in pairs:
                pairs[key] = [0, 0.0]
            pairs[key][0] += 1
            pairs[key][1] += mse
    return {k: {"n": v[0], "mse": v[1] / v[0]} for k, v in sorted(pairs.items())}


def _geometry_summary(
    r_z: np.ndarray,
    r_zhat: np.ndarray,
    r_prev: np.ndarray,
    valid_all: np.ndarray,
    labels: np.ndarray,
    onsets: np.ndarray,
    offsets: np.ndarray,
    shuffle_seed: int,
    stage_perm_seed: int,
) -> dict:
    """Compute paired relative geometry and controls + summary diagnostics."""
    dr_pred = (r_z - r_zhat).astype(np.float32)
    dr_diff = (r_z - r_prev).astype(np.float32)

    ag_pred, nz_pred = C.compute_pairwise_rel_agreement(dr_pred)
    ag_raw, nz_raw = C.compute_pairwise_rel_agreement(r_z)
    ag_diff, nz_diff = C.compute_pairwise_rel_agreement(dr_diff)
    ag_shuf = C.compute_shuffled_anchor_agreement(r_z, r_zhat, seed=shuffle_seed)

    # Participant/time permutation & stage-conditioned permutation controls (eval only!)
    rng = np.random.Generator(np.random.PCG64(int(stage_perm_seed)))
    dr_part_perm = dr_pred.copy()
    dr_stage_perm = dr_pred.copy()
    for si in range(len(offsets) - 1):
        a, b = int(offsets[si]), int(offsets[si + 1])
        v = np.where(valid_all[a:b])[0] + a
        if len(v) > 2:
            for m in range(1, C.NUM_MODS):
                dr_part_perm[v, m, :] = dr_pred[v[rng.permutation(len(v))], m, :]
            # Within-participant stage-conditioned permutation
            for st in range(5):
                vs = v[labels[v] == st]
                if len(vs) > 2:
                    for m in range(1, C.NUM_MODS):
                        dr_stage_perm[vs, m, :] = dr_pred[vs[rng.permutation(len(vs))], m, :]
    ag_part_perm, _ = C.compute_pairwise_rel_agreement(dr_part_perm)
    ag_stage_perm, _ = C.compute_pairwise_rel_agreement(dr_stage_perm)

    trans, stable, _ = P2B.epoch_stability_masks(labels, onsets, offsets)
    ok = valid_all.astype(bool)

    def _stat(arr, mask_s):
        idx = ok & mask_s
        if not np.any(idx):
            return {"mean": None, "abs_mean": None, "n": 0}
        sub = arr[idx]
        return {
            "mean": float(np.mean(sub)),
            "abs_mean": float(np.mean(np.abs(sub))),
            "per_pair": [float(np.mean(sub[:, pi])) for pi in range(len(C.MOD_PAIRS))],
            "n": int(np.sum(idx)),
        }

    ones = np.ones_like(ok)
    summary = {
        "near_zero_pairs": {"pred": nz_pred, "raw": nz_raw, "diff": nz_diff},
        "paired_pred": {"all": _stat(ag_pred, ones), "stable": _stat(ag_pred, stable), "transition": _stat(ag_pred, trans)},
        "raw_current": {"all": _stat(ag_raw, ones), "stable": _stat(ag_raw, stable), "transition": _stat(ag_raw, trans)},
        "ordinary_diff": {"all": _stat(ag_diff, ones), "stable": _stat(ag_diff, stable), "transition": _stat(ag_diff, trans)},
        "shuffled_anchor": {"all": _stat(ag_shuf, ones), "stable": _stat(ag_shuf, stable), "transition": _stat(ag_shuf, trans)},
        "participant_perm": {"all": _stat(ag_part_perm, ones), "stable": _stat(ag_part_perm, stable), "transition": _stat(ag_part_perm, trans)},
        "stage_cond_perm": {"all": _stat(ag_stage_perm, ones), "stable": _stat(ag_stage_perm, stable), "transition": _stat(ag_stage_perm, trans)},
    }
    return summary, ag_pred, ag_raw, ag_diff, ag_shuf


def run_checkpoint(ck: int, verify_only: bool = False):
    t0 = time.time()
    C.verify_protocol_3b()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[3b-pred] ckpt={ck} device={device} start", flush=True)

    ids = A1.split_subject_ids()
    labels = {sp: A1.load_concat_labels(sp, ids[sp]) for sp in ("source_train", "validation", "dev_test")}
    offsets = {sp: A1.load_offsets_and_counts(sp, ids[sp])[2] for sp in ("source_train", "validation", "dev_test")}
    onsets = {sp: A1.load_onsets_concat(sp, ids[sp]) for sp in ("source_train", "validation", "dev_test")}
    disc = {sp: A1.load_discontinuity_concat(sp, ids[sp]) for sp in ("source_train", "validation", "dev_test")}

    nested_raw = json.loads((C.TWOC_PRIVATE / "experts" / "nested_folds.json").read_text())
    nested = {int(k): v for k, v in nested_raw["nested"].items()}

    # Load frozen 1A embeddings
    ez = np.load(C.ONEA_PRIVATE / "embeddings" / f"checkpoint_{ck}.npz")
    emb = {sp: ez[f"{sp}_emb"].astype(np.float32) for sp in ("source_train", "validation", "dev_test")}
    common_val = C.build_common_support_mask(offsets["validation"], disc["validation"], K=C.MAX_K)
    common_dev = C.build_common_support_mask(offsets["dev_test"], disc["dev_test"], K=C.MAX_K)

    out_dir = C.PRIVATE_OUT / "predictors" / f"ckpt_{ck}"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "stage1_summary.json"

    # Global source standardization (for Stage 1 final comparison and final predictors)
    mu_src, sd_src = C.fit_mod_std(emb["source_train"])
    z_src = C.apply_mod_std(emb["source_train"], mu_src, sd_src)
    z_val = C.apply_mod_std(emb["validation"], mu_src, sd_src)
    z_dev = C.apply_mod_std(emb["dev_test"], mu_src, sd_src)

    # ---- STAGE 1: K sweep [1, 4, 8, 16] on final (source_train 90 -> val 20 -> dev 20) ----
    stage1 = {}
    final_k8_preds = {}  # predictor -> {seed -> (val_pred, dev_pred)}
    final_k8_meta = {}
    final_k8_val_mse = {}  # predictor -> list of val mean mse across runs

    for K in C.K_LIST:
        kkey = f"K{K}"
        stage1[kkey] = {}
        hz_s, ha_s, m_s = C.build_causal_history_arrays(z_src, offsets["source_train"], disc["source_train"], K)
        hz_v, ha_v, m_v = C.build_causal_history_arrays(z_val, offsets["validation"], disc["validation"], K)
        hz_d, ha_d, m_d = C.build_causal_history_arrays(z_dev, offsets["dev_test"], disc["dev_test"], K)

        # P0 persistence
        p0_v = C.predict_p0_persistence(hz_v, ha_v)
        p0_d = C.predict_p0_persistence(hz_d, ha_d)
        mse_p0_v = [float(np.mean((z_val[m_v[:, m].astype(bool), m, :] - p0_v[m_v[:, m].astype(bool), m, :]) ** 2)) for m in range(4)]
        mse_p0_d = [float(np.mean((z_dev[m_d[:, m].astype(bool), m, :] - p0_d[m_d[:, m].astype(bool), m, :]) ** 2)) for m in range(4)]

        # P1 hist mean
        p1_v = C.predict_p1_hist_mean(hz_v, ha_v)
        p1_d = C.predict_p1_hist_mean(hz_d, ha_d)

        # P2 ridge
        rmod, ralphas = _fit_eval_ridge(hz_s, ha_s, z_src, m_s, hz_v, ha_v, z_val, m_v)
        p2_v = _eval_ridge_all(rmod, hz_v, ha_v)
        p2_d = _eval_ridge_all(rmod, hz_d, ha_d)
        mse_p2_v = [float(np.mean((z_val[m_v[:, m].astype(bool), m, :] - p2_v[m_v[:, m].astype(bool), m, :]) ** 2)) for m in range(4)]
        mse_p2_d = [float(np.mean((z_dev[m_d[:, m].astype(bool), m, :] - p2_d[m_d[:, m].astype(bool), m, :]) ** 2)) for m in range(4)]

        for pname, pv, pd in (
            ("P0_persistence", p0_v, p0_d),
            ("P1_hist_mean", p1_v, p1_d),
            ("P2_ridge", p2_v, p2_d),
        ):
            stage1[kkey][pname] = {
                "validation": _eval_pred_metrics(z_val, pv, m_v, mse_p0_v, mse_p2_v, labels["validation"], onsets["validation"], offsets["validation"], common_val),
                "dev_test": _eval_pred_metrics(z_dev, pd, m_d, mse_p0_d, mse_p2_d, labels["dev_test"], onsets["dev_test"], offsets["dev_test"], common_dev),
            }
            if pname == "P2_ridge":
                stage1[kkey][pname]["selected_alphas"] = ralphas
            if K == C.PRIMARY_K:
                stage1[kkey][pname]["stage_pairs_dev"] = _stage_pair_diagnostics(z_dev, pd, m_d, labels["dev_test"], offsets["dev_test"], disc["dev_test"])
                final_k8_val_mse[pname] = [stage1[kkey][pname]["validation"]["mean"]["mse"]]
                final_k8_preds[pname] = {"det": (pv, pd)}
        print(f"[3b-pred] ck={ck} K={K} P0/P1/P2 val_mse={np.mean(mse_p0_v):.4f}/{stage1[kkey]['P1_hist_mean']['validation']['mean']['mse']:.4f}/{np.mean(mse_p2_v):.4f}", flush=True)

        # Neural predictors P3 and P4 across all 5 seeds
        for arch in ("P3_mod_gru", "P4_shared_gru"):
            v_list, d_list, eps_list = [], [], []
            if K == C.PRIMARY_K:
                final_k8_preds[arch] = {}
                final_k8_meta[arch] = {}
                final_k8_val_mse[arch] = []
            for ps in C.PROBE_SEEDS:
                wpath = out_dir / f"final_{arch}_K{K}_s{ps}.pt"
                if wpath.is_file():
                    mdl = C.ModalityCausalGRU().to(device) if arch == "P3_mod_gru" else C.SharedMultimodalCausalGRU().to(device)
                    ckd = torch.load(wpath, map_location=device)
                    mdl.load_state_dict(ckd["state_dict"], strict=True)
                    ep_sel = int(ckd["selected_epoch"])
                else:
                    mdl, ep_sel, _ = _train_neural_predictor(
                        device, arch, hz_s, ha_s, z_src, m_s, hz_v, ha_v, z_val, m_v,
                        seed=int(ck) * 100 + int(K) * 10 + int(ps),
                        max_epochs=int(C.PRED_TRAIN_CFG["max_epochs"]),
                    )
                    torch.save({"state_dict": {k: v.cpu() for k, v in mdl.state_dict().items()}, "selected_epoch": ep_sel}, wpath)
                pv = _predict_neural(device, mdl, hz_v, ha_v)
                pd = _predict_neural(device, mdl, hz_d, ha_d)
                vm = _eval_pred_metrics(z_val, pv, m_v, mse_p0_v, mse_p2_v, labels["validation"], onsets["validation"], offsets["validation"], common_val)
                dm = _eval_pred_metrics(z_dev, pd, m_d, mse_p0_d, mse_p2_d, labels["dev_test"], onsets["dev_test"], offsets["dev_test"], common_dev)
                v_list.append(vm); d_list.append(dm); eps_list.append(ep_sel)
                if K == C.PRIMARY_K:
                    final_k8_preds[arch][ps] = (pv, pd)
                    final_k8_meta[arch][ps] = {"selected_epoch": ep_sel}
                    final_k8_val_mse[arch].append(vm["mean"]["mse"])
                del mdl
            # Aggregate mean metrics across seeds
            def _agg(mlist):
                out = {"per_mod": {}, "mean": {}}
                for k in mlist[0]["mean"]:
                    out["mean"][k] = float(np.mean([x["mean"][k] for x in mlist]))
                for mn in C.MODALITIES:
                    out["per_mod"][mn] = {}
                    for k, v in mlist[0]["per_mod"][mn].items():
                        if isinstance(v, (int, float)):
                            out["per_mod"][mn][k] = float(np.mean([x["per_mod"][mn][k] for x in mlist]))
                return out
            stage1[kkey][arch] = {
                "validation": _agg(v_list),
                "dev_test": _agg(d_list),
                "selected_epochs": eps_list,
                "param_count": C.P3_PARAM_COUNT if arch == "P3_mod_gru" else C.P4_PARAM_COUNT,
            }
            print(f"[3b-pred] ck={ck} K={K} {arch} val_mse={stage1[kkey][arch]['validation']['mean']['mse']:.4f} dev_mse={stage1[kkey][arch]['dev_test']['mean']['mse']:.4f} eps={eps_list}", flush=True)

    # Validation-only neural predictor selection (P3 vs P4; never using dev outcomes!)
    mean_v_p3 = float(np.mean(final_k8_val_mse["P3_mod_gru"]))
    mean_v_p4 = float(np.mean(final_k8_val_mse["P4_shared_gru"]))
    val_sel_arch = "P4_shared_gru" if mean_v_p4 <= mean_v_p3 else "P3_mod_gru"
    print(f"[3b-pred] ck={ck} K=8 val_mse P3={mean_v_p3:.5f} P4={mean_v_p4:.5f} -> selected={val_sel_arch}", flush=True)

    # ---- STAGE 2 & 3: Primary K=8 OOF + final residuals, innovation, and paired relative geometry ----
    # Build K=8 OOF predictions strictly inside each outer training fold (60 subjects; ZERO outer-held-out labels/stats!)
    oof_dir = out_dir / "oof_k8"
    oof_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "features_k8"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Compute P0/P1/P2 K=8 OOF once per checkpoint, and P3/P4 K=8 OOF per seed (save atomically)
    hz_v8, ha_v8, m_v8 = C.build_causal_history_arrays(z_val, offsets["validation"], disc["validation"], C.PRIMARY_K)
    hz_d8, ha_d8, m_d8 = C.build_causal_history_arrays(z_dev, offsets["dev_test"], disc["dev_test"], C.PRIMARY_K)
    hz_s8, ha_s8, m_s8 = C.build_causal_history_arrays(z_src, offsets["source_train"], disc["source_train"], C.PRIMARY_K)

    # Precompute ordinary differences (z(t) - z(t-1)) using global src std for final val/dev
    p0_v8 = C.predict_p0_persistence(hz_v8, ha_v8)
    p0_d8 = C.predict_p0_persistence(hz_d8, ha_d8)
    p0_s8 = C.predict_p0_persistence(hz_s8, ha_s8)

    # Select 3 prespecified anchor draws strictly on source_train (for final val/dev)
    valid_all_src = np.all(m_s8.astype(bool), axis=1)
    valid_all_val = np.all(m_v8.astype(bool), axis=1)
    valid_all_dev = np.all(m_d8.astype(bool), axis=1)
    final_anchors = {
        int(aseed): C.select_paired_anchors(ids["source_train"], offsets["source_train"], valid_all_src, ids["source_train"], C.NUM_ANCHORS, aseed)
        for aseed in C.ANCHOR_DRAW_SEEDS
    }

    # Save anchor metadata (indices + counts, NO raw subject IDs in public summary!)
    geom_sensitivity = {}

    for arch in ("P3_mod_gru", "P4_shared_gru"):
        if arch != val_sel_arch:
            continue
        for ps in C.PROBE_SEEDS:
            fpath = cache_dir / f"{arch}_seed_{ps}.npz"
            gpath = cache_dir / f"{arch}_seed_{ps}_geom.json"
            if fpath.is_file() and gpath.is_file():
                continue

            # Fold-disjoint OOF predictor + stats + anchors + PCA-16
            N_src = z_src.shape[0]
            oof_z_f = np.zeros_like(z_src)
            oof_zhat_f = np.zeros_like(z_src)
            oof_p0_f = np.zeros_like(z_src)
            oof_m_f = np.zeros((N_src, 4), dtype=np.uint8)
            oof_diff_norm = np.zeros((N_src, 20), dtype=np.float32)
            oof_innov = np.zeros((N_src, 16), dtype=np.float32)
            oof_rel_paired = np.zeros((N_src, 6), dtype=np.float32)
            oof_rel_shuf = np.zeros((N_src, 6), dtype=np.float32)
            oof_signed_pca = np.zeros((N_src, C.SIGNED_PCA_DIM), dtype=np.float32)
            fold_meta = {}

            for f in range(C.NUM_FOLDS):
                ot_ids = nested[f]["outer_train"]
                ov_ids = nested[f]["outer_val"]
                it_ids = nested[f]["inner_train"]
                iv_ids = nested[f]["inner_val"]
                ot_idx = P2C.epoch_mask_for_subjects(ids["source_train"], offsets["source_train"], ot_ids)
                ov_idx = P2C.epoch_mask_for_subjects(ids["source_train"], offsets["source_train"], ov_ids)

                # Fold-local source-only standardization (strictly outer_train 60!)
                mu_f, sd_f = C.fit_mod_std(emb["source_train"], ot_idx)
                zf_all = C.apply_mod_std(emb["source_train"], mu_f, sd_f)
                hz_all_f, ha_all_f, m_all_f = C.build_causal_history_arrays(zf_all, offsets["source_train"], disc["source_train"], C.PRIMARY_K)
                it_idx = P2C.epoch_mask_for_subjects(ids["source_train"], offsets["source_train"], it_ids)
                iv_idx = P2C.epoch_mask_for_subjects(ids["source_train"], offsets["source_train"], iv_ids)

                # Train OOF predictor strictly on inner_train (45), early-stop on inner_val (15)
                owpath = oof_dir / f"{arch}_f{f}_s{ps}.pt"
                if owpath.is_file():
                    mdl = C.ModalityCausalGRU().to(device) if arch == "P3_mod_gru" else C.SharedMultimodalCausalGRU().to(device)
                    ckd = torch.load(owpath, map_location=device)
                    mdl.load_state_dict(ckd["state_dict"], strict=True)
                    ep_f = int(ckd["selected_epoch"])
                else:
                    mdl, ep_f, _ = _train_neural_predictor(
                        device, arch,
                        hz_all_f[it_idx], ha_all_f[it_idx], zf_all[it_idx], m_all_f[it_idx],
                        hz_all_f[iv_idx], ha_all_f[iv_idx], zf_all[iv_idx], m_all_f[iv_idx],
                        seed=int(ck) * 1000 + f * 100 + int(ps),
                        max_epochs=int(C.PRED_TRAIN_CFG["max_epochs"]),
                    )
                    torch.save({"state_dict": {k: v.cpu() for k, v in mdl.state_dict().items()}, "selected_epoch": ep_f}, owpath)

                zh_ot = _predict_neural(device, mdl, hz_all_f[ot_idx], ha_all_f[ot_idx])
                zh_ov = _predict_neural(device, mdl, hz_all_f[ov_idx], ha_all_f[ov_idx])
                del mdl

                p0_ot = C.predict_p0_persistence(hz_all_f[ot_idx], ha_all_f[ot_idx])
                p0_ov = C.predict_p0_persistence(hz_all_f[ov_idx], ha_all_f[ov_idx])

                # Training-only residual & diff stats (strictly outer_train!)
                st_in = C.compute_innovation_stats(zf_all[ot_idx] - zh_ot, m_all_f[ot_idx])
                st_df = C.compute_innovation_stats(zf_all[ot_idx] - p0_ot, m_all_f[ot_idx])
                df_ov = C.compute_innovation_features(zf_all[ov_idx], p0_ov, m_all_f[ov_idx], st_df)
                cn_ov = np.linalg.norm(zf_all[ov_idx], axis=2).astype(np.float32)
                in_ov = C.compute_innovation_features(zf_all[ov_idx], zh_ov, m_all_f[ov_idx], st_in)

                # Fold-local source-only paired anchors (strictly outer_train!)
                vf_all = np.all(m_all_f.astype(bool), axis=1)
                anc_f = C.select_paired_anchors(ids["source_train"], offsets["source_train"], vf_all, ot_ids, C.NUM_ANCHORS, C.PRIMARY_ANCHOR_SEED)
                az_f = zf_all[anc_f]
                rz_ov = C.compute_relative_repr(zf_all[ov_idx], az_f)
                rzh_ov = C.compute_relative_repr(zh_ov, az_f)
                ag_p_ov, _ = C.compute_pairwise_rel_agreement(rz_ov - rzh_ov)
                ag_s_ov = C.compute_shuffled_anchor_agreement(rz_ov, rzh_ov, seed=C.SHUFFLE_ANCHOR_SEED)

                # Fold-local source-only PCA-16 for signed residuals (strictly outer_train!)
                mu_p, sd_p, V_p = C.fit_signed_pca(zf_all[ot_idx] - zh_ot, m_all_f[ot_idx], C.SIGNED_PCA_DIM)
                spca_ov = C.apply_signed_pca(zf_all[ov_idx] - zh_ov, mu_p, sd_p, V_p)

                oof_z_f[ov_idx] = zf_all[ov_idx]
                oof_zhat_f[ov_idx] = zh_ov
                oof_p0_f[ov_idx] = p0_ov
                oof_m_f[ov_idx] = m_all_f[ov_idx]
                oof_diff_norm[ov_idx] = np.concatenate([df_ov, cn_ov], axis=1)
                oof_innov[ov_idx] = in_ov
                oof_rel_paired[ov_idx] = ag_p_ov
                oof_rel_shuf[ov_idx] = ag_s_ov
                oof_signed_pca[ov_idx] = spca_ov
                fold_meta[f"fold_{f}"] = {"selected_epoch": ep_f, "anchor_idx": anc_f.tolist()}

            # Final source_train 90 -> val/dev features (strictly source_train 90 stats/anchors/PCA!)
            mdl_fin = C.ModalityCausalGRU().to(device) if arch == "P3_mod_gru" else C.SharedMultimodalCausalGRU().to(device)
            mdl_fin.load_state_dict(torch.load(out_dir / f"final_{arch}_K{C.PRIMARY_K}_s{ps}.pt", map_location=device)["state_dict"], strict=True)
            zh_s8 = _predict_neural(device, mdl_fin, hz_s8, ha_s8)
            del mdl_fin
            zh_v8, zh_d8 = final_k8_preds[arch][ps]

            st_in_fin = C.compute_innovation_stats(z_src - zh_s8, m_s8)
            st_df_fin = C.compute_innovation_stats(z_src - p0_s8, m_s8)

            def _build_split(z_sp, zh_sp, p0_sp, m_sp):
                df = C.compute_innovation_features(z_sp, p0_sp, m_sp, st_df_fin)
                cn = np.linalg.norm(z_sp, axis=2).astype(np.float32)
                inn = C.compute_innovation_features(z_sp, zh_sp, m_sp, st_in_fin)
                return np.concatenate([df, cn], axis=1), inn

            val_diff_norm, val_innov = _build_split(z_val, zh_v8, p0_v8, m_v8)
            dev_diff_norm, dev_innov = _build_split(z_dev, zh_d8, p0_d8, m_d8)

            mu_pf, sd_pf, V_pf = C.fit_signed_pca(z_src - zh_s8, m_s8, C.SIGNED_PCA_DIM)
            val_signed_pca = C.apply_signed_pca(z_val - zh_v8, mu_pf, sd_pf, V_pf)
            dev_signed_pca = C.apply_signed_pca(z_dev - zh_d8, mu_pf, sd_pf, V_pf)

            # Paired relative geometry across all 3 prespecified anchor draws
            val_rel_p = dev_rel_p = val_rel_s = dev_rel_s = None
            gs_seed = {}
            for aseed in C.ANCHOR_DRAW_SEEDS:
                az = z_src[final_anchors[aseed]]
                rz_v = C.compute_relative_repr(z_val, az)
                rzh_v = C.compute_relative_repr(zh_v8, az)
                rp_v = C.compute_relative_repr(p0_v8, az)
                rz_d = C.compute_relative_repr(z_dev, az)
                rzh_d = C.compute_relative_repr(zh_d8, az)
                rp_d = C.compute_relative_repr(p0_d8, az)

                g_v, agp_v, _, _, ags_v = _geometry_summary(
                    rz_v, rzh_v, rp_v, valid_all_val, labels["validation"], onsets["validation"], offsets["validation"],
                    C.SHUFFLE_ANCHOR_SEED + aseed, C.STAGE_PERM_SEED + aseed,
                )
                g_d, agp_d, _, _, ags_d = _geometry_summary(
                    rz_d, rzh_d, rp_d, valid_all_dev, labels["dev_test"], onsets["dev_test"], offsets["dev_test"],
                    C.SHUFFLE_ANCHOR_SEED + aseed, C.STAGE_PERM_SEED + aseed,
                )
                gs_seed[f"anchor_{aseed}"] = {"validation": g_v, "dev_test": g_d}
                if aseed == C.PRIMARY_ANCHOR_SEED:
                    val_rel_p, val_rel_s = agp_v, ags_v
                    dev_rel_p, dev_rel_s = agp_d, ags_d

            np.savez(
                fpath,
                arch=arch,
                ckpt=np.int64(ck),
                seed=np.int64(ps),
                oof_diff_norm=oof_diff_norm,
                oof_innov=oof_innov,
                oof_rel_paired=oof_rel_paired,
                oof_rel_shuf=oof_rel_shuf,
                oof_signed_pca=oof_signed_pca,
                val_diff_norm=val_diff_norm,
                val_innov=val_innov,
                val_rel_paired=val_rel_p,
                val_rel_shuf=val_rel_s,
                val_signed_pca=val_signed_pca,
                dev_diff_norm=dev_diff_norm,
                dev_innov=dev_innov,
                dev_rel_paired=dev_rel_p,
                dev_rel_shuf=dev_rel_s,
                dev_signed_pca=dev_signed_pca,
                final_anchor_idx=final_anchors[C.PRIMARY_ANCHOR_SEED],
            )
            gpath.write_text(json.dumps(_clean({"arch": arch, "ckpt": ck, "seed": ps, "folds": fold_meta, "geometry": gs_seed}), indent=2))
            geom_sensitivity[f"seed_{ps}"] = gs_seed
            print(f"[3b-geom] ck={ck} {arch} s={ps} saved cached features + 3-draw geometry", flush=True)

    # Save stage1 + geometry summary
    out_summary = {
        "schema": "pbneuro3b-stage1-summary-v1",
        "checkpoint": ck,
        "val_selected_arch": val_sel_arch,
        "val_mse_k8_p3": mean_v_p3,
        "val_mse_k8_p4": mean_v_p4,
        "stage1": stage1,
        "geometry_sensitivity": geom_sensitivity,
        "final_anchor_indices_primary": final_anchors[C.PRIMARY_ANCHOR_SEED].tolist(),
        "elapsed_sec": float(time.time() - t0),
    }
    res_path.write_text(json.dumps(_clean(out_summary), indent=2))
    print(f"[3b-pred] ck={ck} DONE in {time.time() - t0:.1f}s -> {res_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=int, required=True, choices=list(C.CHECKPOINT_SEEDS))
    args = ap.parse_args()
    run_checkpoint(args.ckpt)


if __name__ == "__main__":
    main()
