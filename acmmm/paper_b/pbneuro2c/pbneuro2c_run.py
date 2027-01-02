#!/usr/bin/env python3
"""PB-NEURO-2C Stage 2: Calibration, raw/cal arms, ablations, diagnosis, selectivity, operating curves."""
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
import pbneuro2c_common as C  # noqa: E402
import pbneuro2b_common as P2B  # noqa: E402
import pbneuro1b_common as B  # noqa: E402
import pbneuro1a_common as A  # noqa: E402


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


def _train_gate(device, x_tr_t, pC_tr_t, pH_tr_t, y_tr_t, u_tr_t,
                x_va_t, pC_va_np, pH_va_np, labels_va, offsets_va,
                seed: int, lambda_u: float, max_epochs: int | None = None):
    cfg = C.CORR_TRAIN_CFG
    bs = int(cfg["batch_size"])
    epochs = int(max_epochs if max_epochs is not None else cfg["max_epochs"])
    clip = float(cfg["prob_clip"])
    Ns = int(x_tr_t.shape[0])
    torch.manual_seed(int(seed))
    model = P2B.CorrectionGate().to(device)
    assert B.param_count_module(model) == C.GATE_PARAM_COUNT
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), betas=tuple(cfg["betas"]),
                            eps=float(cfg["eps"]), weight_decay=float(cfg["weight_decay"]))
    pC_y = pC_tr_t.gather(1, y_tr_t.unsqueeze(1)).squeeze(1)
    pH_y = pH_tr_t.gather(1, y_tr_t.unsqueeze(1)).squeeze(1)
    best_sc = -1.0
    best_ep = -1
    best_st = None
    curve = []
    for ep in range(1, epochs + 1):
        rng = np.random.Generator(np.random.PCG64(int(seed) * 1000 + ep))
        perm = rng.permutation(Ns).astype(np.int64)
        model.train()
        for start in range(0, Ns, bs):
            idx = torch.from_numpy(perm[start:start + bs]).to(device)
            alpha, _ = model(x_tr_t[idx])
            pm = ((1.0 - alpha) * pH_y[idx] + alpha * pC_y[idx]).clamp(min=clip, max=1.0)
            loss = -torch.log(pm).mean()
            if lambda_u > 0.0:
                loss = loss + float(lambda_u) * F.mse_loss(2.0 * alpha - 1.0, u_tr_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            av, _ = model(x_va_t)
            av_np = av.detach().cpu().numpy().astype(np.float32)
        sc = B.primary_val_score(P2B.mixture_probs_np(pC_va_np, pH_va_np, av_np), labels_va, offsets_va)
        curve.append(float(sc))
        if sc > best_sc:
            best_sc = float(sc)
            best_ep = int(ep)
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_st, strict=True)
    model.eval()
    return model, best_st, int(best_ep), float(best_sc), curve


def _calibrate_bundle(logits_npz: dict, labels_src: np.ndarray, labels_val: np.ndarray, family: str):
    """Strictly participant-disjoint temperature calibration.

    OOF: for fold f, fit T using ONLY the other 2 outer folds (fold_id != f).
    Final: fit T using ONLY validation logits; apply to both validation and dev_test.
    """
    fold_id = logits_npz["fold_id"]
    out = {"fold_id": fold_id, "temps_oof": {}, "temps_val": {}}

    for tag, l_oof, l_val, l_dev in (
        ("C", logits_npz["oof_logits_C"], logits_npz["val_logits_C"], logits_npz["dev_logits_C"]),
        ("H", logits_npz[f"oof_logits_{family}"], logits_npz[f"val_logits_{family}"], logits_npz[f"dev_logits_{family}"]),
    ):
        raw_oof = A.softmax_np(l_oof)
        raw_val = A.softmax_np(l_val)
        raw_dev = A.softmax_np(l_dev)
        cal_oof = np.zeros_like(raw_oof)
        temps_f = {}
        for f in range(C.NUM_FOLDS):
            fit_m = (fold_id != f)
            app_m = (fold_id == f)
            tf = C.fit_temperature_nll(l_oof[fit_m], labels_src[fit_m])
            temps_f[str(f)] = float(tf)
            cal_oof[app_m] = C.softmax_scaled(l_oof[app_m], tf)
        tv = C.fit_temperature_nll(l_val, labels_val)
        out[f"raw_oof_{tag}"] = raw_oof
        out[f"raw_val_{tag}"] = raw_val
        out[f"raw_dev_{tag}"] = raw_dev
        out[f"cal_oof_{tag}"] = cal_oof
        out[f"cal_val_{tag}"] = C.softmax_scaled(l_val, tv)
        out[f"cal_dev_{tag}"] = C.softmax_scaled(l_dev, tv)
        out["temps_oof"][tag] = temps_f
        out["temps_val"][tag] = float(tv)

    # 4 independent modality heads
    raw_oof_m = np.zeros_like(logits_npz["oof_logits_mod"], dtype=np.float32)
    cal_oof_m = np.zeros_like(logits_npz["oof_logits_mod"], dtype=np.float32)
    raw_val_m = np.zeros_like(logits_npz["val_logits_mod"], dtype=np.float32)
    cal_val_m = np.zeros_like(logits_npz["val_logits_mod"], dtype=np.float32)
    raw_dev_m = np.zeros_like(logits_npz["dev_logits_mod"], dtype=np.float32)
    cal_dev_m = np.zeros_like(logits_npz["dev_logits_mod"], dtype=np.float32)
    for mi, mn in enumerate(C.MODALITY_HEADS):
        lo, lv, ld = logits_npz["oof_logits_mod"][:, mi], logits_npz["val_logits_mod"][:, mi], logits_npz["dev_logits_mod"][:, mi]
        raw_oof_m[:, mi] = A.softmax_np(lo)
        raw_val_m[:, mi] = A.softmax_np(lv)
        raw_dev_m[:, mi] = A.softmax_np(ld)
        tf_d = {}
        for f in range(C.NUM_FOLDS):
            fit_m = (fold_id != f)
            app_m = (fold_id == f)
            tf = C.fit_temperature_nll(lo[fit_m], labels_src[fit_m])
            tf_d[str(f)] = float(tf)
            cal_oof_m[app_m, mi] = C.softmax_scaled(lo[app_m], tf)
        tv = C.fit_temperature_nll(lv, labels_val)
        cal_val_m[:, mi] = C.softmax_scaled(lv, tv)
        cal_dev_m[:, mi] = C.softmax_scaled(ld, tv)
        out["temps_oof"][f"MOD_{mn}"] = tf_d
        out["temps_val"][f"MOD_{mn}"] = float(tv)
    out["raw_oof_mod"] = raw_oof_m
    out["cal_oof_mod"] = cal_oof_m
    out["raw_val_mod"] = raw_val_m
    out["cal_val_mod"] = cal_val_m
    out["raw_dev_mod"] = raw_dev_m
    out["cal_dev_mod"] = cal_dev_m
    return out


def _eval_arm_all_metrics(preds_by_run, run_keys, labels_dev, offsets_dev, onsets_dev, boot_idx):
    m_by = {mk: {} for mk in C.MAIN_METRICS}
    brier_by, ece_by = {}, {}
    for r in run_keys:
        pd = preds_by_run[r][1]
        m, _ = B.per_participant_metrics(pd, labels_dev, offsets_dev, onsets_dev)
        for mk in C.MAIN_METRICS:
            m_by[mk][r] = m[mk]
        # Participant-averaged Brier & ECE
        npart = len(offsets_dev) - 1
        bv = np.zeros(npart, dtype=np.float64)
        ev = np.zeros(npart, dtype=np.float64)
        for i in range(npart):
            a, b = int(offsets_dev[i]), int(offsets_dev[i + 1])
            bv[i] = C.brier_multiclass(pd[a:b], labels_dev[a:b])
            ev[i] = C.ece_multiclass(pd[a:b], labels_dev[a:b])
        brier_by[r] = bv
        ece_by[r] = ev
    summ = {mk: B.summarize_values(run_keys, m_by[mk], boot_idx) for mk in C.MAIN_METRICS}
    summ["brier"] = B.summarize_values(run_keys, brier_by, boot_idx)
    summ["ece"] = B.summarize_values(run_keys, ece_by, boot_idx)
    return m_by, summ


def _diagnose_harmful(arm_name, preds_by_run, alphas_by_run, cal_bundles, run_keys, labels_dev, offsets_dev, onsets_dev):
    trans, stable, valid_prev = P2B.epoch_stability_masks(labels_dev, onsets_dev, offsets_dev)
    other_b = (~trans) & (~stable)
    N = len(labels_dev)
    prev_y = np.full(N, -1, dtype=np.int64)
    prev_y[1:] = labels_dev[:-1]
    pair_keys = [f"{a}->{b}" for a in C.STAGE_CODES for b in C.STAGE_CODES]

    def _agg_add(store, key, d):
        if key not in store:
            store[key] = {k: 0 for k in d.keys()}
        for k, v in d.items():
            store[key][k] += int(v)

    by_stab, by_tp, by_dis, by_mar, by_modag, by_gate = {}, {}, {}, {}, {}, {}
    pers_tot = {"transition_epochs": 0, "h_ip": 0, "arm_ip": 0, "rec_ip": 0, "rec_ip_cap": 0}
    n_runs = len(run_keys)

    for r in run_keys:
        cb = cal_bundles[r]
        pH = cb["cal_dev_H"]
        pC = cb["cal_dev_C"]
        pM = cb["cal_dev_mod"]
        pA = preds_by_run[r][1]
        ph = pH.argmax(1).astype(np.int64)
        pc = pC.argmax(1).astype(np.int64)
        pa = pA.argmax(1).astype(np.int64)
        pm = pM.argmax(2).astype(np.int64)
        sH = np.sort(pH, axis=1)
        marH = sH[:, -1] - sH[:, -2]
        mod_ag = np.mean((pm == ph[:, None]).astype(np.float64), axis=1)  # in {0, .25, .5, .75, 1}
        al = alphas_by_run[r][1]

        for k, m in (("overall", np.ones(N, dtype=bool)), ("stable", stable), ("transition", trans), ("other_boundary", other_b)):
            _agg_add(by_stab, k, C.harmful_correction_bucket(pa, ph, pc, labels_dev, m))
        # Persistence
        t_idx = trans & valid_prev
        pers_tot["transition_epochs"] += int(np.sum(t_idx))
        pers_tot["h_ip"] += int(np.sum(t_idx & (ph == prev_y)))
        pers_tot["arm_ip"] += int(np.sum(t_idx & (pa == prev_y)))
        pers_tot["rec_ip"] += int(np.sum(t_idx & (ph == prev_y) & (pc == labels_dev)))
        pers_tot["rec_ip_cap"] += int(np.sum(t_idx & (ph == prev_y) & (pc == labels_dev) & (pa == labels_dev)))

        for k, m in (("agree", pc == ph), ("disagree", pc != ph)):
            _agg_add(by_dis, k, C.harmful_correction_bucket(pa, ph, pc, labels_dev, m))
        for lo, hi in C.MARGIN_BINS:
            k = f"[{lo:.1f},{hi:.2f})"
            _agg_add(by_mar, k, C.harmful_correction_bucket(pa, ph, pc, labels_dev, (marH >= lo) & (marH < hi)))
        for fv in (0.0, 0.25, 0.50, 0.75, 1.00):
            k = f"{fv:.2f}"
            _agg_add(by_modag, k, C.harmful_correction_bucket(pa, ph, pc, labels_dev, np.abs(mod_ag - fv) < 1e-6))
        for lo, hi in C.GATE_BINS:
            k = f"[{lo:.1f},{hi:.2f})"
            _agg_add(by_gate, k, C.harmful_correction_bucket(pa, ph, pc, labels_dev, (al >= lo) & (al < hi)))
        for pk in pair_keys:
            a_i = C.STAGE_CODES.index(pk.split("->")[0])
            b_i = C.STAGE_CODES.index(pk.split("->")[1])
            m = valid_prev & (prev_y == a_i) & (labels_dev == b_i)
            _agg_add(by_tp, pk, C.harmful_correction_bucket(pa, ph, pc, labels_dev, m))

    def _finalize(store):
        out = {}
        for k, d in store.items():
            ov = d["override_total"]
            rt = d["recoverable_total"]
            out[k] = {
                "mean_n_epochs": float(d["n_epochs"] / n_runs),
                "mean_corrected": float(d["corrected"] / n_runs),
                "mean_introduced": float(d["introduced"] / n_runs),
                "mean_both_wrong_changes": float(d["both_wrong_changes"] / n_runs),
                "mean_net": float(d["net_corrections"] / n_runs),
                "override_precision": float(d["override_correct"] / ov) if ov > 0 else None,
                "recoverable_capture": float(d["recoverable_captured"] / rt) if rt > 0 else None,
                "override_rate": float(ov / d["n_epochs"]) if d["n_epochs"] > 0 else None,
            }
        return out

    te = pers_tot["transition_epochs"]
    rip = pers_tot["rec_ip"]
    return {
        "arm": arm_name,
        "by_stability": _finalize(by_stab),
        "by_disagreement": _finalize(by_dis),
        "by_h_margin": _finalize(by_mar),
        "by_modality_agreement": _finalize(by_modag),
        "by_gate_strength": _finalize(by_gate),
        "by_transition_pair": _finalize(by_tp),
        "persistence": {
            "h_ip_rate": float(pers_tot["h_ip"] / te) if te > 0 else None,
            "arm_ip_rate": float(pers_tot["arm_ip"] / te) if te > 0 else None,
            "rec_ip_mean": float(rip / n_runs),
            "rec_ip_capture_rate": float(pers_tot["rec_ip_cap"] / rip) if rip > 0 else None,
        },
    }


def _selectivity_curves(arm_name, preds_by_run, alphas_by_run, cal_bundles, run_keys, labels_dev, offsets_dev, onsets_dev, boot_idx):
    fixed_out = {}
    for tau in C.SELECTIVITY_THRESHOLDS:
        f1s, fcrs, exrs, pm1rs = {}, {}, {}, {}
        covs, corrs, intros, nets = [], [], [], []
        for r in run_keys:
            cb = cal_bundles[r]
            pH = cb["cal_dev_H"]
            pM = preds_by_run[r][1]
            al = alphas_by_run[r][1]
            sw = (al >= tau)
            p_sel = np.where(sw[:, None], pM, pH).astype(np.float32)
            covs.append(float(np.mean(sw)))
            pa = p_sel.argmax(1)
            ph = pH.argmax(1)
            corrs.append(int(np.sum((ph != labels_dev) & (pa == labels_dev))))
            intros.append(int(np.sum((ph == labels_dev) & (pa != labels_dev))))
            nets.append(corrs[-1] - intros[-1])
            m, _ = B.per_participant_metrics(p_sel, labels_dev, offsets_dev, onsets_dev)
            f1s[r] = m["primary_subject_macro_f1"]
            fcrs[r] = m["false_changes_per_hour"]
            exrs[r] = m["exact_transition_recall"]
            pm1rs[r] = m["one_to_one_recall"]
        fixed_out[str(float(tau))] = {
            "tau": float(tau),
            "dev_coverage": float(np.mean(covs)),
            "mean_corrected": float(np.mean(corrs)),
            "mean_introduced": float(np.mean(intros)),
            "mean_net": float(np.mean(nets)),
            "primary_f1": B.summarize_values(run_keys, f1s, boot_idx),
            "false_changes_per_hour": B.summarize_values(run_keys, fcrs, boot_idx)["point"],
            "exact_transition_recall": B.summarize_values(run_keys, exrs, boot_idx)["point"],
            "one_to_one_recall": B.summarize_values(run_keys, pm1rs, boot_idx)["point"],
        }

    val_cov_out = {}
    for tr in C.SELECTIVITY_TARGET_RATES:
        f1s, fcrs, exrs, pm1rs = {}, {}, {}, {}
        covs, taus, corrs, intros, nets = [], [], [], [], []
        for r in run_keys:
            cb = cal_bundles[r]
            av = alphas_by_run[r][0]
            ad = alphas_by_run[r][1]
            tau = C.select_threshold_for_target_rate(av, tr)
            taus.append(tau)
            sw = (ad >= tau)
            pH = cb["cal_dev_H"]
            pM = preds_by_run[r][1]
            p_sel = np.where(sw[:, None], pM, pH).astype(np.float32)
            covs.append(float(np.mean(sw)))
            pa = p_sel.argmax(1)
            ph = pH.argmax(1)
            corrs.append(int(np.sum((ph != labels_dev) & (pa == labels_dev))))
            intros.append(int(np.sum((ph == labels_dev) & (pa != labels_dev))))
            nets.append(corrs[-1] - intros[-1])
            m, _ = B.per_participant_metrics(p_sel, labels_dev, offsets_dev, onsets_dev)
            f1s[r] = m["primary_subject_macro_f1"]
            fcrs[r] = m["false_changes_per_hour"]
            exrs[r] = m["exact_transition_recall"]
            pm1rs[r] = m["one_to_one_recall"]
        val_cov_out[str(float(tr))] = {
            "target_val_rate": float(tr),
            "val_tau_mean": float(np.mean(taus)),
            "dev_realized_coverage": float(np.mean(covs)),
            "mean_corrected": float(np.mean(corrs)),
            "mean_introduced": float(np.mean(intros)),
            "mean_net": float(np.mean(nets)),
            "primary_f1": B.summarize_values(run_keys, f1s, boot_idx),
            "false_changes_per_hour": B.summarize_values(run_keys, fcrs, boot_idx)["point"],
            "exact_transition_recall": B.summarize_values(run_keys, exrs, boot_idx)["point"],
            "one_to_one_recall": B.summarize_values(run_keys, pm1rs, boot_idx)["point"],
        }
    return {"fixed_thresholds": fixed_out, "val_target_rates": val_cov_out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "PB_NEURO2C_PROTOCOL_FROZEN.json"))
    ap.add_argument("--family", required=True, choices=["GRU", "TCN"])
    ap.add_argument("--smoke", action="store_true", help="Fast 1-bundle, 1-epoch smoke test")
    args = ap.parse_args()
    t0 = time.time()
    fam = args.family
    if not args.smoke:
        C.verify_protocol_2c(Path(args.protocol))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()

    ids = A.split_subject_ids()
    splits = ("source_train", "validation", "dev_test")
    offsets = {sp: A.load_offsets_and_counts(sp, ids[sp])[2] for sp in splits}
    labels = {sp: A.load_concat_labels(sp, ids[sp]).astype(np.int64) for sp in splits}
    onsets = {sp: A.load_onsets_concat(sp, ids[sp]) for sp in splits}
    disc_mod = {sp: A.load_discontinuity_concat(sp, ids[sp]) for sp in splits}
    sigq = {sp: P2B.load_signal_quality_concat(sp, ids[sp]) for sp in splits}
    disc_any_val = np.any(disc_mod["validation"] > 0, axis=1)
    disc_any_dev = np.any(disc_mod["dev_test"] > 0, axis=1)

    run_keys = [(ck, ps) for ck in C.CHECKPOINT_SEEDS for ps in C.PROBE_SEEDS]
    if args.smoke:
        run_keys = run_keys[:1]
    boot_idx = A.make_bootstrap_indices(n=len(ids["dev_test"]), reps=C.BOOTSTRAP_REPS, seed=C.BOOTSTRAP_SEED)
    y_src_t = torch.from_numpy(labels["source_train"]).to(device)

    out_fam = C.PRIVATE_OUT / "runs" / fam
    out_fam.mkdir(parents=True, exist_ok=True)
    (C.PRIVATE_OUT / "results").mkdir(parents=True, exist_ok=True)

    # 1. Calibrate all 15 expert bundles & build raw/cal features
    cal_bundles = {}
    exp_diag = {"raw": {}, "cal": {}, "temps_val": {}, "temps_oof": {}}
    for ck, ps in run_keys:
        lz = dict(np.load(C.PRIVATE_OUT / "experts" / f"ckpt_{ck}" / f"probe_seed_{ps}" / "expert_logits.npz"))
        cb = _calibrate_bundle(lz, labels["source_train"], labels["validation"], fam)
        # Save calibrated bundle privately for independent verifier
        if not args.smoke:
            cal_dir = out_fam / "calibration"
            cal_dir.mkdir(parents=True, exist_ok=True)
            np.savez(
                cal_dir / f"ckpt_{ck}_seed_{ps}.npz",
                fold_id=cb["fold_id"],
                raw_oof_C=cb["raw_oof_C"], raw_oof_H=cb["raw_oof_H"], raw_oof_mod=cb["raw_oof_mod"],
                cal_oof_C=cb["cal_oof_C"], cal_oof_H=cb["cal_oof_H"], cal_oof_mod=cb["cal_oof_mod"],
                raw_val_C=cb["raw_val_C"], raw_val_H=cb["raw_val_H"], raw_val_mod=cb["raw_val_mod"],
                cal_val_C=cb["cal_val_C"], cal_val_H=cb["cal_val_H"], cal_val_mod=cb["cal_val_mod"],
                raw_dev_C=cb["raw_dev_C"], raw_dev_H=cb["raw_dev_H"], raw_dev_mod=cb["raw_dev_mod"],
                cal_dev_C=cb["cal_dev_C"], cal_dev_H=cb["cal_dev_H"], cal_dev_mod=cb["cal_dev_mod"],
            )
        # Precompute features for raw and cal
        for mode in ("raw", "cal"):
            cb[f"{mode}_x_src"] = P2B.build_correction_features(
                cb[f"{mode}_oof_C"], cb[f"{mode}_oof_H"], cb[f"{mode}_oof_mod"],
                sigq["source_train"], offsets["source_train"], disc_mod["source_train"],
            )
            cb[f"{mode}_x_val"] = P2B.build_correction_features(
                cb[f"{mode}_val_C"], cb[f"{mode}_val_H"], cb[f"{mode}_val_mod"],
                sigq["validation"], offsets["validation"], disc_mod["validation"],
            )
            cb[f"{mode}_x_dev"] = P2B.build_correction_features(
                cb[f"{mode}_dev_C"], cb[f"{mode}_dev_H"], cb[f"{mode}_dev_mod"],
                sigq["dev_test"], offsets["dev_test"], disc_mod["dev_test"],
            )
            cb[f"{mode}_u_src"] = P2B.utility_target(cb[f"{mode}_oof_C"], cb[f"{mode}_oof_H"], labels["source_train"])
        cal_bundles[(ck, ps)] = cb
        exp_diag["temps_val"][f"{ck}_{ps}"] = cb["temps_val"]
        exp_diag["temps_oof"][f"{ck}_{ps}"] = cb["temps_oof"]

    # Expert calibration table (raw vs cal on dev_test for C, H, and 4 modality heads)
    for mode in ("raw", "cal"):
        for tag in ("C", "H") + tuple(f"MOD_{m}" for m in C.MODALITIES):
            nlls, brs, eces, f1s = [], [], [], []
            for r in run_keys:
                cb = cal_bundles[r]
                if tag.startswith("MOD_"):
                    mi = C.MODALITIES.index(tag[4:])
                    pd = cb[f"{mode}_dev_mod"][:, mi]
                else:
                    pd = cb[f"{mode}_dev_{tag}"]
                m, _ = B.per_participant_metrics(pd, labels["dev_test"], offsets["dev_test"], onsets["dev_test"])
                f1s.append(float(np.mean(m["primary_subject_macro_f1"])))
                nlls.append(float(np.mean(m["nll"])))
                brs.append(C.brier_multiclass(pd, labels["dev_test"]))
                eces.append(C.ece_multiclass(pd, labels["dev_test"]))
            exp_diag[mode][tag] = {
                "dev_f1": float(np.mean(f1s)), "dev_nll": float(np.mean(nlls)),
                "dev_brier": float(np.mean(brs)), "dev_ece": float(np.mean(eces)),
            }

    # 2. Main matrix: raw and calibrated C / H / AVG / WAVG / G / U / MG / MU
    max_ep_use = 1 if args.smoke else int(C.CORR_TRAIN_CFG["max_epochs"])
    modes_res = {}
    cal_preds_store = {}
    cal_alphas_store = {}
    cal_sel_lu = {}

    for mode in ("raw", "cal"):
        preds = {a: {} for a in C.MAIN_ARMS}
        alphas = {a: {} for a in ("WAVG",) + C.LEARNED_MAIN_ARMS}
        sel_cfg = {}
        grid_log = {}
        wavg_alphas = {}

        for r in run_keys:
            cb = cal_bundles[r]
            pCv, pHv = cb[f"{mode}_val_C"], cb[f"{mode}_val_H"]
            pCd, pHd = cb[f"{mode}_dev_C"], cb[f"{mode}_dev_H"]
            preds["C"][r] = (pCv, pCd)
            preds["H"][r] = (pHv, pHd)
            preds["AVG"][r] = (0.5 * (pHv + pCv), 0.5 * (pHd + pCd))
            wa, wsc = C.select_wavg_alpha(pCv, pHv, labels["validation"], offsets["validation"])
            wavg_alphas[f"{r[0]}_{r[1]}"] = {"alpha": float(wa), "val_f1": float(wsc)}
            preds["WAVG"][r] = (
                ((1.0 - wa) * pHv + wa * pCv).astype(np.float32),
                ((1.0 - wa) * pHd + wa * pCd).astype(np.float32),
            )
            alphas["WAVG"][r] = (np.full(len(pCv), wa, dtype=np.float32), np.full(len(pCd), wa, dtype=np.float32))

        for arm in C.LEARNED_MAIN_ARMS:
            use_mm = arm in ("MG", "MU")
            cands = (0.0,) if (args.smoke and arm in ("U", "MU")) else C.LOSS_GRID[arm]
            grid_log[arm] = []
            best_lu = None
            best_mv = -1.0
            best_arts = None
            for lu in cands:
                rscores = []
                arts = {}
                for ck, ps in run_keys:
                    cb = cal_bundles[(ck, ps)]
                    x_tr = torch.from_numpy(P2B.apply_feature_mask_np(cb[f"{mode}_x_src"], use_mm)).to(device)
                    x_va = torch.from_numpy(P2B.apply_feature_mask_np(cb[f"{mode}_x_val"], use_mm)).to(device)
                    x_de = torch.from_numpy(P2B.apply_feature_mask_np(cb[f"{mode}_x_dev"], use_mm)).to(device)
                    pCt = torch.from_numpy(cb[f"{mode}_oof_C"]).to(device)
                    pHt = torch.from_numpy(cb[f"{mode}_oof_H"]).to(device)
                    ut = torch.from_numpy(cb[f"{mode}_u_src"]).to(device)
                    mod, st, bep, bsc, crv = _train_gate(
                        device, x_tr, pCt, pHt, y_src_t, ut, x_va,
                        cb[f"{mode}_val_C"], cb[f"{mode}_val_H"], labels["validation"], offsets["validation"],
                        seed=int(ps), lambda_u=float(lu), max_epochs=max_ep_use,
                    )
                    with torch.no_grad():
                        av = mod(x_va)[0].detach().cpu().numpy().astype(np.float32)
                        ad = mod(x_de)[0].detach().cpu().numpy().astype(np.float32)
                    pv = P2B.mixture_probs_np(cb[f"{mode}_val_C"], cb[f"{mode}_val_H"], av)
                    pd = P2B.mixture_probs_np(cb[f"{mode}_dev_C"], cb[f"{mode}_dev_H"], ad)
                    rscores.append(float(bsc))
                    arts[(ck, ps)] = {"state": st, "best_epoch": bep, "best_val_f1": bsc,
                                      "av": av, "ad": ad, "pv": pv, "pd": pd}
                    del mod, x_tr, x_va, x_de, pCt, pHt, ut
                mv = float(np.mean(rscores))
                grid_log[arm].append({"lambda_u": float(lu), "mean_val_f1": mv,
                                      "per_run": {f"{ck}_{ps}": float(s) for (ck, ps), s in zip(run_keys, rscores)}})
                print(f"[2c {fam} {mode} {arm}] lu={lu} mean_val_f1={mv:.5f}", flush=True)
                if mv > best_mv:
                    best_mv = mv
                    best_lu = float(lu)
                    best_arts = arts
            sel_cfg[arm] = {"lambda_u": best_lu, "use_multimodal": use_mm, "mean_val_f1": best_mv}
            if mode == "cal":
                cal_sel_lu[arm] = best_lu
            for (ck, ps), art in best_arts.items():
                preds[arm][(ck, ps)] = (art["pv"], art["pd"])
                alphas[arm][(ck, ps)] = (art["av"], art["ad"])
                if not args.smoke:
                    rdir = out_fam / mode / arm / f"ckpt_{ck}_seed_{ps}"
                    rdir.mkdir(parents=True, exist_ok=True)
                    torch.save({"family": fam, "mode": mode, "arm": arm, "lambda_u": best_lu,
                                "selected_epoch": art["best_epoch"], "state_dict": art["state"]}, rdir / "gate.pt")
                    np.savez(rdir / "predictions.npz", val_probs=art["pv"], dev_probs=art["pd"],
                             val_alpha=art["av"], dev_alpha=art["ad"])

        # Save analytic predictions for verifier
        if not args.smoke:
            for arm in ("C", "H", "AVG", "WAVG"):
                for (ck, ps) in run_keys:
                    rdir = out_fam / mode / arm / f"ckpt_{ck}_seed_{ps}"
                    rdir.mkdir(parents=True, exist_ok=True)
                    pv, pd = preds[arm][(ck, ps)]
                    np.savez(rdir / "predictions.npz", val_probs=pv, dev_probs=pd)

        if mode == "cal":
            cal_preds_store = preds
            cal_alphas_store = alphas

        # Evaluate arms & contrasts
        m_arr = {}
        arm_sum = {}
        for arm in C.MAIN_ARMS:
            mb, sm = _eval_arm_all_metrics(preds[arm], run_keys, labels["dev_test"], offsets["dev_test"], onsets["dev_test"], boot_idx)
            m_arr[arm] = mb
            arm_sum[arm] = {"metrics": sm, "selected_config": sel_cfg.get(arm)}

        contrasts = {}
        key_pvals = {}
        for a, b in C.ALL_CONTRASTS:
            ckey = f"{a}-{b}"
            contrasts[ckey] = {mk: B.summarize_contrast(run_keys, m_arr[a][mk], m_arr[b][mk], boot_idx)
                               for mk in ("primary_subject_macro_f1", "fixed5_subject_macro_f1", "nll",
                                          "stable_interior_accuracy", "transition_epoch_accuracy",
                                          "exact_transition_recall", "one_to_one_recall", "false_changes_per_hour")}
            if (a, b) in C.KEY_CONTRASTS:
                key_pvals[ckey] = contrasts[ckey]["primary_subject_macro_f1"]["p_two_sided_bootstrap"]
        key_holm = B.holm_adjust(key_pvals)
        for ckey, hp in key_holm.items():
            contrasts[ckey]["primary_subject_macro_f1"]["p_holm_4_key"] = float(hp)

        # 1B Operating curves (all 5 frozen targets, validation-only delta)
        op_curves = {arm: {} for arm in C.MAIN_ARMS}
        if not args.smoke:
            for arm in C.MAIN_ARMS:
                op_m = {ti: {mk: {} for mk in C.MAIN_METRICS} for ti in range(len(C.ONEB_OPERATING_TARGETS))}
                val_res_l = {ti: [] for ti in range(len(C.ONEB_OPERATING_TARGETS))}
                sel_d_l = {ti: [] for ti in range(len(C.ONEB_OPERATING_TARGETS))}
                for r in run_keys:
                    pv, pd = preds[arm][r]
                    vg = B.hysteresis_grid_predictions(pv, offsets["validation"], disc_any_val, C.HYSTERESIS_GRID)
                    vf = np.array([
                        np.mean([B.fcr_fast_from_pred(labels["validation"][int(offsets["validation"][si]):int(offsets["validation"][si + 1])],
                                                      vg[d, int(offsets["validation"][si]):int(offsets["validation"][si + 1])],
                                                      onsets["validation"][int(offsets["validation"][si]):int(offsets["validation"][si + 1])])
                                 for si in range(len(offsets["validation"]) - 1)])
                        for d in range(len(C.HYSTERESIS_GRID))
                    ])
                    dg = B.hysteresis_grid_predictions(pd, offsets["dev_test"], disc_any_dev, C.HYSTERESIS_GRID)
                    for ti, tgt in enumerate(C.ONEB_OPERATING_TARGETS):
                        di, dv, vr = P2B.select_validation_delta(vf, tgt, C.HYSTERESIS_GRID)
                        val_res_l[ti].append(vr)
                        sel_d_l[ti].append(dv)
                        md, _ = B.per_participant_hard_metrics(dg[di], pd, labels["dev_test"], offsets["dev_test"], onsets["dev_test"])
                        for mk in C.MAIN_METRICS:
                            op_m[ti][mk][r] = md[mk]
                for ti, tgt in enumerate(C.ONEB_OPERATING_TARGETS):
                    ms = {mk: B.summarize_values(run_keys, op_m[ti][mk], boot_idx) for mk in C.MAIN_METRICS}
                    rf = ms["false_changes_per_hour"]["point"]
                    vr = val_res_l[ti]
                    op_curves[arm][str(float(tgt))] = {
                        "target": float(tgt),
                        "val_coverage": float(np.mean(np.abs(vr) <= C.OPERATING_TARGET_TOL)),
                        "val_mean_abs_res": float(np.mean(np.abs(vr))),
                        "selected_delta_mean": float(np.mean(sel_d_l[ti])),
                        "dev_realized_fcr": rf,
                        "dev_minus_target": float(rf - tgt) if rf is not None else None,
                        "dev_abs_res": float(abs(rf - tgt)) if rf is not None else None,
                        "metrics": ms,
                    }

        modes_res[mode] = {
            "wavg_alphas": wavg_alphas,
            "grid_search": grid_log,
            "selected_configs": sel_cfg,
            "arms": arm_sum,
            "contrasts": contrasts,
            "key_holm_4": key_holm,
            "operating_curves": op_curves,
        }
        p_mw = contrasts["MG-WAVG"]["primary_subject_macro_f1"]
        print(f"[2c {fam} {mode} SUMMARY] MG-WAVG F1={p_mw['delta']:+.4f} [{p_mw['ci_low']:+.4f},{p_mw['ci_high']:+.4f}]", flush=True)

    # 3. Calibrated multimodal mechanism isolation (primary MG, secondary MU)
    abl_results = {}
    for obj_name, lu_use in (("MG", 0.0), ("MU", cal_sel_lu.get("MU", 0.1))):
        # Base reference F1s reused from main calibrated matrix
        abl_m = {}
        abl_sum = {}
        for ref_arm, ref_name in (("G", "G"), (obj_name, "MG_full")):
            mb, sm = _eval_arm_all_metrics(cal_preds_store[ref_arm], run_keys, labels["dev_test"], offsets["dev_test"], onsets["dev_test"], boot_idx)
            abl_m[ref_name] = mb
            abl_sum[ref_name] = sm

        cfg_list = C.ABLATION_NEW_CONFIGS[:2] if args.smoke else C.ABLATION_NEW_CONFIGS
        for cfg in cfg_list:
            pr_cfg = {}
            for ck, ps in run_keys:
                cb = cal_bundles[(ck, ps)]
                x_tr = torch.from_numpy(C.apply_ablation_mask(cb["cal_x_src"], cb["cal_oof_C"], cb["cal_oof_H"], cb["cal_oof_mod"], cfg)).to(device)
                x_va = torch.from_numpy(C.apply_ablation_mask(cb["cal_x_val"], cb["cal_val_C"], cb["cal_val_H"], cb["cal_val_mod"], cfg)).to(device)
                x_de = torch.from_numpy(C.apply_ablation_mask(cb["cal_x_dev"], cb["cal_dev_C"], cb["cal_dev_H"], cb["cal_dev_mod"], cfg)).to(device)
                pCt = torch.from_numpy(cb["cal_oof_C"]).to(device)
                pHt = torch.from_numpy(cb["cal_oof_H"]).to(device)
                ut = torch.from_numpy(cb["cal_u_src"]).to(device)
                mod, st, bep, bsc, _ = _train_gate(
                    device, x_tr, pCt, pHt, y_src_t, ut, x_va,
                    cb["cal_val_C"], cb["cal_val_H"], labels["validation"], offsets["validation"],
                    seed=int(ps), lambda_u=float(lu_use), max_epochs=max_ep_use,
                )
                with torch.no_grad():
                    av = mod(x_va)[0].detach().cpu().numpy().astype(np.float32)
                    ad = mod(x_de)[0].detach().cpu().numpy().astype(np.float32)
                pv = P2B.mixture_probs_np(cb["cal_val_C"], cb["cal_val_H"], av)
                pd = P2B.mixture_probs_np(cb["cal_dev_C"], cb["cal_dev_H"], ad)
                pr_cfg[(ck, ps)] = (pv, pd)
                if not args.smoke:
                    adir = out_fam / "ablations" / obj_name / cfg / f"ckpt_{ck}_seed_{ps}"
                    adir.mkdir(parents=True, exist_ok=True)
                    torch.save({"cfg": cfg, "obj": obj_name, "lambda_u": float(lu_use), "state_dict": st}, adir / "gate.pt")
                    np.savez(adir / "predictions.npz", val_probs=pv, dev_probs=pd, val_alpha=av, dev_alpha=ad)
                del mod, x_tr, x_va, x_de, pCt, pHt, ut
            mb, sm = _eval_arm_all_metrics(pr_cfg, run_keys, labels["dev_test"], offsets["dev_test"], onsets["dev_test"], boot_idx)
            abl_m[cfg] = mb
            abl_sum[cfg] = sm
            print(f"[2c {fam} abl {obj_name} {cfg}] dev_F1={sm['primary_subject_macro_f1']['point']:.4f} NLL={sm['nll']['point']:.4f}", flush=True)

        # Contrasts & Holm families (only on full run)
        abl_contrasts = {}
        grp_p, mod_p = {}, {}
        if not args.smoke:
            for cfg in C.ABLATION_GROUP_ADD:
                k = f"{cfg}-G"
                c = B.summarize_contrast(run_keys, abl_m[cfg]["primary_subject_macro_f1"], abl_m["G"]["primary_subject_macro_f1"], boot_idx)
                abl_contrasts[k] = c
                grp_p[k] = c["p_two_sided_bootstrap"]
            for cfg in C.ABLATION_GROUP_LOO:
                k = f"{cfg}-MG_full"
                c = B.summarize_contrast(run_keys, abl_m[cfg]["primary_subject_macro_f1"], abl_m["MG_full"]["primary_subject_macro_f1"], boot_idx)
                abl_contrasts[k] = c
                grp_p[k] = c["p_two_sided_bootstrap"]
            grp_holm = B.holm_adjust(grp_p)
            for k, hp in grp_holm.items():
                abl_contrasts[k]["p_holm_8_group"] = float(hp)
            for cfg in C.ABLATION_MOD_LOO:
                k = f"{cfg}-MG_full"
                c = B.summarize_contrast(run_keys, abl_m[cfg]["primary_subject_macro_f1"], abl_m["MG_full"]["primary_subject_macro_f1"], boot_idx)
                abl_contrasts[k] = c
                mod_p[k] = c["p_two_sided_bootstrap"]
            mod_holm = B.holm_adjust(mod_p)
            for k, hp in mod_holm.items():
                abl_contrasts[k]["p_holm_4_modality"] = float(hp)
        abl_results[obj_name] = {"lambda_u": float(lu_use), "arms": abl_sum, "contrasts": abl_contrasts}

    # 4. Harmful correction diagnosis (calibrated MG, MU, WAVG vs H)
    harmful = {}
    selectivity = {}
    for arm in ("WAVG", "MG", "MU"):
        harmful[arm] = _diagnose_harmful(arm, cal_preds_store[arm], cal_alphas_store[arm], cal_bundles,
                                         run_keys, labels["dev_test"], offsets["dev_test"], onsets["dev_test"])
        if arm in ("MG", "MU"):
            selectivity[arm] = _selectivity_curves(arm, cal_preds_store[arm], cal_alphas_store[arm], cal_bundles,
                                                   run_keys, labels["dev_test"], offsets["dev_test"], onsets["dev_test"], boot_idx)

    out_obj = {
        "schema": "pbneuro2c-family-results-v1",
        "family": fam,
        "generated_utc": C.utcnow(),
        "elapsed_s": float(time.time() - t0),
        "smoke": bool(args.smoke),
        "expert_calibration": exp_diag,
        "modes": modes_res,
        "ablations_calibrated": abl_results,
        "harmful_correction_diagnosis": harmful,
        "selectivity_curves": selectivity,
    }
    out_path = C.PRIVATE_OUT / "results" / (f"{fam}_smoke.json" if args.smoke else f"{fam}_results.json")
    out_path.write_text(json.dumps(_clean(out_obj), indent=2))
    print(json.dumps({"status": "FAMILY_COMPLETE", "family": fam, "elapsed_s": out_obj["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()
