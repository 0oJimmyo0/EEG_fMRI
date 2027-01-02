#!/usr/bin/env python3
"""PB-NEURO-3A execution: leakage-safe OOF B/A, selective correctors, evaluation, and diagnostics."""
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
import pbneuro3a_common as C  # noqa: E402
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


def _train_a_inner(device, x_tr_t, pC_tr_t, pH_tr_t, y_tr_t, x_va_t, pC_va_np, pH_va_np,
                   labels_va_all, eval_idx_np, offsets_all, seed: int, max_epochs: int = 20):
    """Train 2C add_dis_conf gate on inner-train (45 subjects), early-stop on inner-val (15 subjects)."""
    bs = 512
    clip = 1e-7
    torch.manual_seed(int(seed))
    model = P2B.CorrectionGate().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)
    pCy = pC_tr_t.gather(1, y_tr_t.unsqueeze(1)).squeeze(1)
    pHy = pH_tr_t.gather(1, y_tr_t.unsqueeze(1)).squeeze(1)
    pos_map = {int(g): p for p, g in enumerate(eval_idx_np)}
    n_tr = int(x_tr_t.shape[0])
    best_sc = -1.0
    best_ep = 1
    best_st = None
    for ep in range(1, max_epochs + 1):
        rng = np.random.Generator(np.random.PCG64(int(seed) * 1000 + ep))
        perm = rng.permutation(n_tr).astype(np.int64)
        model.train()
        for start in range(0, n_tr, bs):
            idx = torch.from_numpy(perm[start:start + bs]).to(device)
            alpha, _ = model(x_tr_t[idx])
            pm = ((1.0 - alpha) * pHy[idx] + alpha * pCy[idx]).clamp(min=clip, max=1.0)
            loss = -torch.log(pm).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            av = model(x_va_t)[0].detach().cpu().numpy().astype(np.float32)
        pv = P2B.mixture_probs_np(pC_va_np, pH_va_np, av)
        pred = pv.argmax(1).astype(np.int64)
        vals = []
        for si in range(len(offsets_all) - 1):
            a, b = int(offsets_all[si]), int(offsets_all[si + 1])
            if a in pos_map:
                p0 = pos_map[a]
                p1 = p0 + (b - a)
                vals.append(A1.subject_metrics_bundle(labels_va_all[a:b], pred[p0:p1], pv[p0:p1])["primary_subject_macro_f1"])
        sc = float(np.mean(vals))
        if sc > best_sc:
            best_sc = sc
            best_ep = ep
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_st, strict=True)
    model.eval()
    return model, best_ep, best_sc


def _train_selector(device, x_tr_t, y3_tr_t, x_va_t, y3_va_t, seed: int, max_epochs: int = 25):
    """Train compact 3-class MLP on disagreement epochs; select best epoch by val disagreement NLL."""
    bs = int(C.SEL_TRAIN_CFG["batch_size"])
    torch.manual_seed(int(seed))
    model = C.SelectiveCorrectorMLP().to(device)
    assert B1.param_count_module(model) == C.SEL_PARAM_COUNT
    opt = torch.optim.AdamW(model.parameters(), lr=float(C.SEL_TRAIN_CFG["lr"]),
                            betas=tuple(C.SEL_TRAIN_CFG["betas"]), eps=float(C.SEL_TRAIN_CFG["eps"]),
                            weight_decay=float(C.SEL_TRAIN_CFG["weight_decay"]))
    n_tr = int(x_tr_t.shape[0])
    best_nll = 1e9
    best_ep = 1
    best_st = None
    for ep in range(1, max_epochs + 1):
        rng = np.random.Generator(np.random.PCG64(int(seed) * 1000 + ep))
        perm = rng.permutation(n_tr).astype(np.int64)
        model.train()
        for start in range(0, n_tr, bs):
            idx = torch.from_numpy(perm[start:start + bs]).to(device)
            logits = model(x_tr_t[idx])
            loss = F.cross_entropy(logits, y3_tr_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = model(x_va_t)
            vnll = float(F.cross_entropy(vl, y3_va_t).item())
        if vnll < best_nll:
            best_nll = vnll
            best_ep = ep
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_st, strict=True)
    model.eval()
    return model, best_st, int(best_ep), float(best_nll)


def _headroom_stats(pJ_l, pB_l, labels, onsets, offsets):
    trans, stable, _ = P2B.epoch_stability_masks(labels, onsets, offsets)
    N = len(labels)
    rows = []
    part_dis = []
    for pJ, pB in zip(pJ_l, pB_l):
        prJ, prB = pJ.argmax(1), pB.argmax(1)
        dis = (prJ != prB)
        j_ok = (prJ == labels)
        b_ok = (prB == labels)
        ora_pred = np.where(dis & j_ok & (~b_ok), prJ, prB)
        f1_b = np.mean([A1.subject_metrics_bundle(labels[int(offsets[i]):int(offsets[i + 1])],
                                                  prB[int(offsets[i]):int(offsets[i + 1])],
                                                  pB[int(offsets[i]):int(offsets[i + 1])])["primary_subject_macro_f1"]
                        for i in range(len(offsets) - 1)])
        f1_o = np.mean([A1.subject_metrics_bundle(labels[int(offsets[i]):int(offsets[i + 1])],
                                                  ora_pred[int(offsets[i]):int(offsets[i + 1])],
                                                  pB[int(offsets[i]):int(offsets[i + 1])])["primary_subject_macro_f1"]
                        for i in range(len(offsets) - 1)])
        part_dis.append([int(np.sum(dis[int(offsets[i]):int(offsets[i + 1])])) for i in range(len(offsets) - 1)])
        rows.append({
            "disagree": int(np.sum(dis)),
            "disagree_rate": float(np.mean(dis)),
            "plus_j_only": int(np.sum(dis & j_ok & (~b_ok))),
            "minus_b_only": int(np.sum(dis & b_ok & (~j_ok))),
            "both_wrong_diff": int(np.sum(dis & (~b_ok) & (~j_ok))),
            "both_correct": int(np.sum((~dis) & b_ok)),
            "both_wrong_same": int(np.sum((~dis) & (~b_ok))),
            "stable_disagree": int(np.sum(dis & stable)),
            "stable_plus": int(np.sum(dis & stable & j_ok & (~b_ok))),
            "stable_minus": int(np.sum(dis & stable & b_ok & (~j_ok))),
            "trans_disagree": int(np.sum(dis & trans)),
            "trans_plus": int(np.sum(dis & trans & j_ok & (~b_ok))),
            "trans_minus": int(np.sum(dis & trans & b_ok & (~j_ok))),
            "b_f1": float(f1_b), "oracle_f1": float(f1_o), "oracle_delta_f1": float(f1_o - f1_b),
        })
    pmean = np.mean(np.array(part_dis, dtype=np.float64), axis=0)
    out = {k: float(np.mean([r[k] for r in rows])) for k in rows[0].keys()}
    out["participant_disagree_min"] = float(np.min(pmean))
    out["participant_disagree_median"] = float(np.median(pmean))
    out["participant_disagree_max"] = float(np.max(pmean))
    return out


def _eval_arm(preds_by_run, run_keys, labels_dev, offsets_dev, onsets_dev, boot_idx):
    m_by = {mk: {} for mk in C.MAIN_METRICS}
    brier_by, ece_part_by, ece_pool_vals = {}, {}, []
    for r in run_keys:
        pd = preds_by_run[r][1]
        m, _ = B1.per_participant_metrics(pd, labels_dev, offsets_dev, onsets_dev)
        for mk in C.MAIN_METRICS:
            m_by[mk][r] = m[mk]
        npart = len(offsets_dev) - 1
        bv = np.zeros(npart, dtype=np.float64)
        ev = np.zeros(npart, dtype=np.float64)
        for i in range(npart):
            a, b = int(offsets_dev[i]), int(offsets_dev[i + 1])
            bv[i] = P2C.brier_multiclass(pd[a:b], labels_dev[a:b])
            ev[i] = P2C.ece_multiclass(pd[a:b], labels_dev[a:b])
        brier_by[r] = bv
        ece_part_by[r] = ev
        ece_pool_vals.append(P2C.ece_multiclass(pd, labels_dev))
    sm = {mk: B1.summarize_values(run_keys, m_by[mk], boot_idx) for mk in C.MAIN_METRICS}
    sm["brier"] = B1.summarize_values(run_keys, brier_by, boot_idx)
    sm["ece_participant_mean"] = B1.summarize_values(run_keys, ece_part_by, boot_idx)
    sm["ece_pooled"] = {"point": float(np.mean(ece_pool_vals))}
    return m_by, sm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "PB_NEURO3A_PROTOCOL_FROZEN.json"))
    ap.add_argument("--family", required=True, choices=["GRU", "TCN"])
    args = ap.parse_args()
    t0 = time.time()
    fam = args.family
    C.verify_protocol_3a(Path(args.protocol))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()

    ids = A1.split_subject_ids()
    splits = ("source_train", "validation", "dev_test")
    offsets = {sp: A1.load_offsets_and_counts(sp, ids[sp])[2] for sp in splits}
    labels = {sp: A1.load_concat_labels(sp, ids[sp]).astype(np.int64) for sp in splits}
    onsets = {sp: A1.load_onsets_concat(sp, ids[sp]) for sp in splits}
    disc_mod = {sp: A1.load_discontinuity_concat(sp, ids[sp]) for sp in splits}
    sigq = {sp: P2B.load_signal_quality_concat(sp, ids[sp]) for sp in splits}
    outer_folds, nested = P2C.make_nested_folds(ids["source_train"])
    run_keys = [(ck, ps) for ck in C.CHECKPOINT_SEEDS for ps in C.PROBE_SEEDS]
    boot_idx = A1.make_bootstrap_indices(n=len(ids["dev_test"]), reps=C.BOOTSTRAP_REPS, seed=C.BOOTSTRAP_SEED)

    out_fam = C.PRIVATE_OUT / "runs" / fam
    oof_dir = out_fam / "oof_ba"
    oof_dir.mkdir(parents=True, exist_ok=True)
    (C.PRIVATE_OUT / "results").mkdir(parents=True, exist_ok=True)

    # 1. Leakage-safe outer 3-fold OOF for B (WAVG) and A (MG add_dis_conf) + load exact 2C final predictions
    bundles = {}
    oof_meta = {}
    for ck, ps in run_keys:
        cz = np.load(C.TWOC_PRIVATE / "runs" / fam / "calibration" / f"ckpt_{ck}_seed_{ps}.npz")
        fold_id = cz["fold_id"]
        cal_oof_C = cz["cal_oof_C"].astype(np.float32)
        cal_oof_H = cz["cal_oof_H"].astype(np.float32)
        cal_oof_mod = cz["cal_oof_mod"].astype(np.float32)
        cal_val_C = cz["cal_val_C"].astype(np.float32)
        cal_val_H = cz["cal_val_H"].astype(np.float32)
        cal_val_mod = cz["cal_val_mod"].astype(np.float32)
        cal_dev_C = cz["cal_dev_C"].astype(np.float32)
        cal_dev_H = cz["cal_dev_H"].astype(np.float32)
        cal_dev_mod = cz["cal_dev_mod"].astype(np.float32)

        # Load exact 2C final val/dev predictions for B (WAVG) and A (MG add_dis_conf)
        bz = np.load(C.TWOC_PRIVATE / "runs" / fam / "cal" / "WAVG" / f"ckpt_{ck}_seed_{ps}" / "predictions.npz")
        az = np.load(C.TWOC_PRIVATE / "runs" / fam / "ablations" / "MG" / "add_dis_conf" / f"ckpt_{ck}_seed_{ps}" / "predictions.npz")
        val_B, dev_B = bz["val_probs"].astype(np.float32), bz["dev_probs"].astype(np.float32)
        val_A, dev_A = az["val_probs"].astype(np.float32), az["dev_probs"].astype(np.float32)

        # Compute 2C 101-d features for dis_conf slice [56:77] & A_f training
        x2c_src = P2B.build_correction_features(cal_oof_C, cal_oof_H, cal_oof_mod, sigq["source_train"], offsets["source_train"], disc_mod["source_train"])
        x2c_val = P2B.build_correction_features(cal_val_C, cal_val_H, cal_val_mod, sigq["validation"], offsets["validation"], disc_mod["validation"])
        x2c_dev = P2B.build_correction_features(cal_dev_C, cal_dev_H, cal_dev_mod, sigq["dev_test"], offsets["dev_test"], disc_mod["dev_test"])

        # Fit B_f and A_f strictly inside each outer training fold (60 subjects; ZERO outer-held-out labels!)
        oof_cache = oof_dir / f"ckpt_{ck}_seed_{ps}.npz"
        if oof_cache.is_file():
            oz = np.load(oof_cache)
            oof_B = oz["oof_B"].astype(np.float32)
            oof_A = oz["oof_A"].astype(np.float32)
            b_alphas = oz["b_alphas"].tolist()
            a_eps = oz["a_eps"].tolist()
        else:
            oof_B = np.zeros_like(cal_oof_C)
            oof_A = np.zeros_like(cal_oof_C)
            b_alphas, a_eps = [], []
            x_adc_src = P2C.apply_ablation_mask(x2c_src, cal_oof_C, cal_oof_H, cal_oof_mod, "add_dis_conf")
            for f in range(C.NUM_FOLDS):
                out_tr = P2C.epoch_mask_for_subjects(ids["source_train"], offsets["source_train"], nested[f]["outer_train"])
                out_va = P2C.epoch_mask_for_subjects(ids["source_train"], offsets["source_train"], nested[f]["outer_val"])
                in_tr = P2C.epoch_mask_for_subjects(ids["source_train"], offsets["source_train"], nested[f]["inner_train"])
                in_va = P2C.epoch_mask_for_subjects(ids["source_train"], offsets["source_train"], nested[f]["inner_val"])

                # B_f: static WAVG alpha selected on outer_train (60 subjects) by participant macro-F1
                pos_ot = {int(g): p for p, g in enumerate(out_tr)}
                best_f1_b = -1.0; best_al_b = 0.5
                for al in P2C.WAVG_ALPHA_GRID:
                    pm = (1.0 - float(al)) * cal_oof_H[out_tr] + float(al) * cal_oof_C[out_tr]
                    pr = pm.argmax(1).astype(np.int64)
                    scs = []
                    for si in range(len(offsets["source_train"]) - 1):
                        a0, b0 = int(offsets["source_train"][si]), int(offsets["source_train"][si + 1])
                        if a0 in pos_ot:
                            p0 = pos_ot[a0]; p1 = p0 + (b0 - a0)
                            scs.append(A1.subject_metrics_bundle(labels["source_train"][a0:b0], pr[p0:p1], pm[p0:p1])["primary_subject_macro_f1"])
                    sc = float(np.mean(scs))
                    if sc > best_f1_b + 1e-15 or (abs(sc - best_f1_b) <= 1e-15 and (abs(al - 0.5), al) < (abs(best_al_b - 0.5), best_al_b)):
                        best_f1_b = sc; best_al_b = float(al)
                b_alphas.append(best_al_b)
                oof_B[out_va] = ((1.0 - best_al_b) * cal_oof_H[out_va] + best_al_b * cal_oof_C[out_va]).astype(np.float32)

                # A_f: MG add_dis_conf trained on inner_train (45), early-stopped on inner_val (15)
                x_it = torch.from_numpy(x_adc_src[in_tr]).to(device)
                pC_it = torch.from_numpy(cal_oof_C[in_tr]).to(device)
                pH_it = torch.from_numpy(cal_oof_H[in_tr]).to(device)
                y_it = torch.from_numpy(labels["source_train"][in_tr]).to(device)
                x_iv = torch.from_numpy(x_adc_src[in_va]).to(device)
                m_a, ep_a, _ = _train_a_inner(
                    device, x_it, pC_it, pH_it, y_it, x_iv,
                    cal_oof_C[in_va], cal_oof_H[in_va], labels["source_train"], in_va,
                    offsets["source_train"], seed=int(ps) * 10 + f, max_epochs=20,
                )
                a_eps.append(int(ep_a))
                with torch.no_grad():
                    a_ov = m_a(torch.from_numpy(x_adc_src[out_va]).to(device))[0].detach().cpu().numpy().astype(np.float32)
                oof_A[out_va] = P2B.mixture_probs_np(cal_oof_C[out_va], cal_oof_H[out_va], a_ov)
                del m_a, x_it, pC_it, pH_it, y_it, x_iv
            np.savez(oof_cache, fold_id=fold_id, oof_B=oof_B, oof_A=oof_A,
                     b_alphas=np.array(b_alphas, dtype=np.float64), a_eps=np.array(a_eps, dtype=np.int64))

        oof_meta[f"{ck}_{ps}"] = {"b_alphas": b_alphas, "a_eps": a_eps}
        bundles[(ck, ps)] = {
            "oof_B": oof_B, "oof_A": oof_A, "oof_C": cal_oof_C, "oof_H": cal_oof_H, "dc_src": x2c_src[:, 56:77],
            "val_B": val_B, "val_A": val_A, "val_C": cal_val_C, "val_H": cal_val_H, "dc_val": x2c_val[:, 56:77],
            "dev_B": dev_B, "dev_A": dev_A, "dev_C": cal_dev_C, "dev_H": cal_dev_H, "dc_dev": x2c_dev[:, 56:77],
        }
        print(f"[3a {fam} oof ck{ck} s{ps}] b_alphas={b_alphas} a_eps={a_eps}", flush=True)

    # 2. Headroom diagnostics on validation & dev_test
    headroom = {}
    for sp in ("validation", "dev_test"):
        pfx = "val" if sp == "validation" else "dev"
        headroom[sp] = {}
        for cand in ("A", "C"):
            headroom[sp][f"{cand}_vs_B"] = _headroom_stats(
                [bundles[r][f"{pfx}_{cand}"] for r in run_keys],
                [bundles[r][f"{pfx}_B"] for r in run_keys],
                labels[sp], onsets[sp], offsets[sp],
            )
            hs = headroom[sp][f"{cand}_vs_B"]
            print(f"[3a {fam} headroom {sp} {cand}_vs_B] dis={hs['disagree']:.1f} (+)={hs['plus_j_only']:.1f} (-)={hs['minus_b_only']:.1f} ora_dF1={hs['oracle_delta_f1']:+.4f}", flush=True)

    # 3. Train selective correctors & evaluate all arms
    preds_by_arm = {arm: {} for arm in C.ARMS}
    for r in run_keys:
        b = bundles[r]
        for arm, key in (("H", "H"), ("C", "C"), ("B", "B"), ("A", "A")):
            preds_by_arm[arm][r] = (b[f"val_{key}"], b[f"dev_{key}"])

    sel_meta = {}
    sw_diag = {}
    risk_cov = {}

    for cand in ("A", "C"):
        # Confidence-margin baseline CONF_cand
        conf_taus = {}
        for r in run_keys:
            b = bundles[r]
            sc_v = b[f"val_{cand}"].max(1) - b["val_B"].max(1)
            sc_d = b[f"dev_{cand}"].max(1) - b["dev_B"].max(1)
            tau, _, _ = C.select_threshold_val(b["val_B"], b[f"val_{cand}"], sc_v, labels["validation"], offsets["validation"], C.CONF_THRESHOLDS)
            pv, _ = C.apply_switch(b["val_B"], b[f"val_{cand}"], sc_v, tau)
            pd, _ = C.apply_switch(b["dev_B"], b[f"dev_{cand}"], sc_d, tau)
            preds_by_arm[f"CONF_{cand}"][r] = (pv, pd)
            conf_taus[f"{r[0]}_{r[1]}"] = float(tau)
        sel_meta[f"CONF_{cand}"] = {"taus": conf_taus}

        # Selective MLPs: fused (SEL_F_{cand}) and multimodal (SEL_M_{cand})
        for use_mm, prefix in ((False, f"SEL_F_{cand}"), (True, f"SEL_M_{cand}")):
            q_val_all, q_dev_all = {}, {}
            ep_log, vnll_log = {}, {}
            for ck, ps in run_keys:
                b = bundles[(ck, ps)]
                xs = C.apply_sel_mask(C.build_selective_features(b["oof_B"], b[f"oof_{cand}"], b["oof_C"], b["oof_H"], b["dc_src"], offsets["source_train"], disc_mod["source_train"]), use_mm)
                xv = C.apply_sel_mask(C.build_selective_features(b["val_B"], b[f"val_{cand}"], b["val_C"], b["val_H"], b["dc_val"], offsets["validation"], disc_mod["validation"]), use_mm)
                xd = C.apply_sel_mask(C.build_selective_features(b["dev_B"], b[f"dev_{cand}"], b["dev_C"], b["dev_H"], b["dc_dev"], offsets["dev_test"], disc_mod["dev_test"]), use_mm)

                dis_s, y3_s = C.disagreement_labels(b[f"oof_{cand}"], b["oof_B"], labels["source_train"])
                dis_v, y3_v = C.disagreement_labels(b[f"val_{cand}"], b["val_B"], labels["validation"])
                x_tr_t = torch.from_numpy(xs[dis_s]).to(device)
                y_tr_t = torch.from_numpy(y3_s[dis_s]).to(device)
                x_va_t = torch.from_numpy(xv[dis_v]).to(device)
                y_va_t = torch.from_numpy(y3_v[dis_v]).to(device)

                seed_sel = int(ps) * 100 + (10 if cand == "A" else 20)
                model, state, bep, bnll = _train_selector(device, x_tr_t, y_tr_t, x_va_t, y_va_t, seed=seed_sel, max_epochs=int(C.SEL_TRAIN_CFG["max_epochs"]))
                with torch.no_grad():
                    qv = torch.softmax(model(torch.from_numpy(xv).to(device)), dim=-1).detach().cpu().numpy().astype(np.float32)
                    qd = torch.softmax(model(torch.from_numpy(xd).to(device)), dim=-1).detach().cpu().numpy().astype(np.float32)
                q_val_all[(ck, ps)] = qv
                q_dev_all[(ck, ps)] = qd
                ep_log[f"{ck}_{ps}"] = int(bep)
                vnll_log[f"{ck}_{ps}"] = float(bnll)

                sdir = out_fam / "selectors" / prefix / f"ckpt_{ck}_seed_{ps}"
                sdir.mkdir(parents=True, exist_ok=True)
                torch.save({"family": fam, "arm": prefix, "cand": cand, "use_mm": use_mm,
                            "selected_epoch": int(bep), "val_dis_nll": float(bnll), "state_dict": state}, sdir / "selector.pt")
                np.savez(sdir / "q3.npz", val_q3=qv, dev_q3=qd)
                del model, x_tr_t, y_tr_t, x_va_t, y_va_t

            # Apply lambda=1.0 (and sensitivity 1.5, 2.0 for SEL_M_{cand})
            lam_list = C.ALL_LAMBDAS if use_mm else (C.PRIMARY_LAMBDA,)
            for lam in lam_list:
                arm_name = prefix if lam == 1.0 else f"{prefix}_l{int(round(lam * 10))}"
                taus_l = {}
                rc_tmp = {t: {"cov": [], "f1": [], "net": [], "corr": [], "intro": [], "prec": []} for t in C.SCORE_THRESHOLDS}
                for r in run_keys:
                    b = bundles[r]
                    qv, qd = q_val_all[r], q_dev_all[r]
                    sc_v = qv[:, 2] - float(lam) * qv[:, 0]
                    sc_d = qd[:, 2] - float(lam) * qd[:, 0]
                    tau, _, _ = C.select_threshold_val(b["val_B"], b[f"val_{cand}"], sc_v, labels["validation"], offsets["validation"], C.SCORE_THRESHOLDS)
                    pv, _ = C.apply_switch(b["val_B"], b[f"val_{cand}"], sc_v, tau)
                    pd, sw_d = C.apply_switch(b["dev_B"], b[f"dev_{cand}"], sc_d, tau)
                    preds_by_arm[arm_name][r] = (pv, pd)
                    taus_l[f"{r[0]}_{r[1]}"] = float(tau)
                    pdir = out_fam / "arms" / arm_name / f"ckpt_{r[0]}_seed_{r[1]}"
                    pdir.mkdir(parents=True, exist_ok=True)
                    np.savez(pdir / "predictions.npz", val_probs=pv, dev_probs=pd, val_score=sc_v.astype(np.float32), dev_score=sc_d.astype(np.float32))
                    if lam == 1.0:
                        for t in C.SCORE_THRESHOLDS:
                            pt, swt = C.apply_switch(b["dev_B"], b[f"dev_{cand}"], sc_d, t)
                            pr_t = pt.argmax(1); pr_b = b["dev_B"].argmax(1)
                            b_ok = (pr_b == labels["dev_test"]); t_ok = (pr_t == labels["dev_test"])
                            corr = int(np.sum((~b_ok) & t_ok & swt))
                            intro = int(np.sum(b_ok & (~t_ok) & swt))
                            sw_n = int(np.sum(swt))
                            rc_tmp[t]["cov"].append(float(np.mean(swt)))
                            rc_tmp[t]["corr"].append(corr)
                            rc_tmp[t]["intro"].append(intro)
                            rc_tmp[t]["net"].append(corr - intro)
                            rc_tmp[t]["prec"].append(float(np.sum(t_ok & swt) / sw_n) if sw_n > 0 else np.nan)
                            rc_tmp[t]["f1"].append(B1.primary_val_score(pt, labels["dev_test"], offsets["dev_test"]))
                sel_meta[arm_name] = {"lambda": float(lam), "taus": taus_l, "epochs": ep_log, "val_dis_nll": vnll_log}
                if lam == 1.0:
                    risk_cov[arm_name] = {
                        str(float(t)): {
                            "tau": float(t),
                            "dev_coverage": float(np.mean(rc_tmp[t]["cov"])),
                            "mean_corrected": float(np.mean(rc_tmp[t]["corr"])),
                            "mean_introduced": float(np.mean(rc_tmp[t]["intro"])),
                            "mean_net": float(np.mean(rc_tmp[t]["net"])),
                            "switch_precision": float(np.nanmean(rc_tmp[t]["prec"])) if not np.all(np.isnan(rc_tmp[t]["prec"])) else None,
                            "primary_f1": float(np.mean(rc_tmp[t]["f1"])),
                        }
                        for t in C.SCORE_THRESHOLDS
                    }

    # Save analytic arms privately for verifier
    for arm in ("H", "C", "B", "A", "CONF_A", "CONF_C"):
        for r in run_keys:
            pdir = out_fam / "arms" / arm / f"ckpt_{r[0]}_seed_{r[1]}"
            pdir.mkdir(parents=True, exist_ok=True)
            pv, pd = preds_by_arm[arm][r]
            np.savez(pdir / "predictions.npz", val_probs=pv, dev_probs=pd)

    # 4. Full metrics, contrasts, Holm-4 & switch diagnostics
    m_arr, arms_sum = {}, {}
    for arm in C.ARMS:
        mb, sm = _eval_arm(preds_by_arm[arm], run_keys, labels["dev_test"], offsets["dev_test"], onsets["dev_test"], boot_idx)
        m_arr[arm] = mb
        arms_sum[arm] = {"metrics": sm}
        if arm not in ("H", "C", "B"):
            cand = "C" if arm.endswith("_C") or "_C_" in arm or arm == "C" else "A"
            scs = [C.switch_metrics(preds_by_arm[arm][r][1].argmax(1), bundles[r]["dev_B"].argmax(1),
                                    bundles[r][f"dev_{cand}"].argmax(1), labels["dev_test"], onsets["dev_test"], offsets["dev_test"])
                   for r in run_keys]
            agg = {}
            for sp in ("overall", "stable", "transition", "other_boundary"):
                keys = list(scs[0][sp].keys())
                tot = {k: sum(x[sp][k] for x in scs) for k in keys}
                d = {f"mean_{k}": float(v / len(scs)) for k, v in tot.items()}
                d["switch_precision"] = float(tot["switch_correct"] / tot["switched"]) if tot["switched"] > 0 else None
                d["oracle_capture"] = float(tot["oracle_captured"] / tot["oracle_total"]) if tot["oracle_total"] > 0 else None
                d["disagree_switch_rate"] = float(tot["switched"] / tot["disagree"]) if tot["disagree"] > 0 else None
                d["overall_switch_rate"] = float(tot["switched"] / tot["n_epochs"]) if tot["n_epochs"] > 0 else None
                if sp == "transition":
                    d["b_ip_rate"] = float(tot["b_ip"] / tot["n_epochs"]) if tot["n_epochs"] > 0 else None
                    d["out_ip_rate"] = float(tot["out_ip"] / tot["n_epochs"]) if tot["n_epochs"] > 0 else None
                agg[sp] = d
            sw_diag[arm] = agg

    contrasts = {}
    key_p = {}
    for a, b in C.ALL_CONTRASTS:
        ckey = f"{a}-{b}"
        contrasts[ckey] = {mk: B1.summarize_contrast(run_keys, m_arr[a][mk], m_arr[b][mk], boot_idx)
                           for mk in ("primary_subject_macro_f1", "fixed5_subject_macro_f1", "nll",
                                      "stable_interior_accuracy", "transition_epoch_accuracy",
                                      "exact_transition_recall", "one_to_one_recall", "false_changes_per_hour")}
        if (a, b) in C.KEY_CONTRASTS:
            key_p[ckey] = contrasts[ckey]["primary_subject_macro_f1"]["p_two_sided_bootstrap"]
    key_holm = B1.holm_adjust(key_p)
    for ckey, hp in key_holm.items():
        contrasts[ckey]["primary_subject_macro_f1"]["p_holm_4_key"] = float(hp)

    p_pri = contrasts["SEL_M_A-B"]["primary_subject_macro_f1"]
    print(f"[3a {fam} SUMMARY] SEL_M_A-B F1={p_pri['delta']:+.4f} [{p_pri['ci_low']:+.4f},{p_pri['ci_high']:+.4f}] ({p_pri['positive_participants']}/{p_pri['negative_participants']})", flush=True)

    out = {
        "schema": "pbneuro3a-family-results-v1",
        "family": fam,
        "generated_utc": C.utcnow(),
        "elapsed_s": float(time.time() - t0),
        "oof_meta": oof_meta,
        "headroom": headroom,
        "selector_meta": sel_meta,
        "arms": arms_sum,
        "contrasts": contrasts,
        "key_holm_4": key_holm,
        "switch_diagnostics": sw_diag,
        "risk_coverage_curves": risk_cov,
    }
    (C.PRIVATE_OUT / "results" / f"{fam}_results.json").write_text(json.dumps(_clean(out), indent=2))
    print(json.dumps({"status": "FAMILY_3A_COMPLETE", "family": fam, "elapsed_s": out["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()
