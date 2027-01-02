#!/usr/bin/env python3
"""PB-NEURO-3B Stage 4: matched lightweight downstream probes F0..F5 on real HMC."""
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
import pbneuro3a_common as P3A  # noqa: E402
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


def _train_stage_probe(
    device: torch.device,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    offsets_va: np.ndarray,
    seed: int,
    max_epochs: int = 20,
):
    """Train 5-class ProbeMLP; early-stop by validation participant macro-F1."""
    bs = int(C.PROBE_TRAIN_CFG["batch_size"])
    torch.manual_seed(int(seed))
    model = C.ProbeMLP(C.PROBE_TOTAL_DIM, 5).to(device)
    assert B1.param_count_module(model) == C.PROBE_STAGE_PARAMS
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(C.PROBE_TRAIN_CFG["lr"]),
        betas=tuple(C.PROBE_TRAIN_CFG["betas"]),
        eps=float(C.PROBE_TRAIN_CFG["eps"]),
        weight_decay=float(C.PROBE_TRAIN_CFG["weight_decay"]),
    )
    xt = torch.from_numpy(x_tr).to(device)
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    xv = torch.from_numpy(x_va).to(device)
    n_tr = len(x_tr)
    best_sc = -1.0
    best_ep = 1
    best_st = None
    for ep in range(1, max_epochs + 1):
        rng = np.random.Generator(np.random.PCG64(int(seed) * 1000 + ep))
        perm = torch.from_numpy(rng.permutation(n_tr).astype(np.int64)).to(device)
        model.train()
        for s in range(0, n_tr, bs):
            ii = perm[s:s + bs]
            loss = F.cross_entropy(model(xt[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = F.softmax(model(xv), dim=-1).cpu().numpy().astype(np.float32)
        pr = pv.argmax(1).astype(np.int64)
        scs = [
            A1.subject_metrics_bundle(y_va[int(offsets_va[i]):int(offsets_va[i + 1])],
                                      pr[int(offsets_va[i]):int(offsets_va[i + 1])],
                                      pv[int(offsets_va[i]):int(offsets_va[i + 1])])["primary_subject_macro_f1"]
            for i in range(len(offsets_va) - 1)
        ]
        sc = float(np.mean(scs))
        if sc > best_sc:
            best_sc = sc
            best_ep = ep
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_st, strict=True)
    model.eval()
    return model, int(best_ep), float(best_sc)


def _train_bin_probe(
    device: torch.device,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    seed: int,
    max_epochs: int = 20,
):
    """Train binary ProbeMLP (BCEWithLogitsLoss); early-stop by validation NLL."""
    bs = int(C.PROBE_TRAIN_CFG["batch_size"])
    torch.manual_seed(int(seed))
    model = C.ProbeMLP(C.PROBE_TOTAL_DIM, 1).to(device)
    assert B1.param_count_module(model) == C.PROBE_BIN_PARAMS
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(C.PROBE_TRAIN_CFG["lr"]),
        betas=tuple(C.PROBE_TRAIN_CFG["betas"]),
        eps=float(C.PROBE_TRAIN_CFG["eps"]),
        weight_decay=float(C.PROBE_TRAIN_CFG["weight_decay"]),
    )
    xt = torch.from_numpy(x_tr).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    xv = torch.from_numpy(x_va).to(device)
    yv = torch.from_numpy(y_va.astype(np.float32)).to(device)
    n_tr = len(x_tr)
    best_nll = 1e9
    best_ep = 1
    best_st = None
    for ep in range(1, max_epochs + 1):
        rng = np.random.Generator(np.random.PCG64(int(seed) * 1000 + ep))
        perm = torch.from_numpy(rng.permutation(n_tr).astype(np.int64)).to(device)
        model.train()
        for s in range(0, n_tr, bs):
            ii = perm[s:s + bs]
            logits = model(xt[ii]).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = model(xv).squeeze(-1)
            vnll = float(F.binary_cross_entropy_with_logits(vl, yv).item())
        if vnll < best_nll:
            best_nll = vnll
            best_ep = ep
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_st, strict=True)
    model.eval()
    return model, int(best_ep), float(best_nll)


def _std_fit_apply(x_tr: np.ndarray, x_va: np.ndarray, x_de: np.ndarray, active_slice: slice):
    """Standardize only active non-zero columns using source_train statistics."""
    mu = np.zeros(x_tr.shape[1], dtype=np.float64)
    sd = np.ones(x_tr.shape[1], dtype=np.float64)
    m = x_tr[:, active_slice].astype(np.float64)
    mu[active_slice] = m.mean(axis=0)
    sd[active_slice] = np.maximum(m.std(axis=0), C.NORM_EPS)
    out = []
    for x in (x_tr, x_va, x_de):
        xo = np.zeros_like(x, dtype=np.float32)
        xo[:, active_slice] = np.clip((x[:, active_slice].astype(np.float64) - mu[active_slice]) / sd[active_slice], -10.0, 10.0).astype(np.float32)
        out.append(xo)
    return out[0], out[1], out[2]


def _std_arm(x_tr: np.ndarray, x_va: np.ndarray, x_de: np.ndarray, arm: str):
    """Fit source-only standardization on active columns only (keep masked slots strictly 0.0)."""
    active = np.zeros(C.PROBE_TOTAL_DIM, dtype=bool)
    active[0:82] = True
    if arm in ("F1", "F2", "F3", "F4", "F5"):
        active[C.SLICE_DIFF] = True
    if arm in ("F2", "F3", "F4"):
        active[C.SLICE_INNOV] = True
    if arm in ("F3", "F4"):
        active[C.SLICE_REL] = True
    if arm == "F5":
        active[C.SLICE_SIGNED] = True
    mu = np.zeros(C.PROBE_TOTAL_DIM, dtype=np.float64)
    sd = np.ones(C.PROBE_TOTAL_DIM, dtype=np.float64)
    mu[active] = x_tr[:, active].astype(np.float64).mean(axis=0)
    sd[active] = np.maximum(x_tr[:, active].astype(np.float64).std(axis=0), C.NORM_EPS)
    res = []
    for x in (x_tr, x_va, x_de):
        xo = np.zeros_like(x, dtype=np.float32)
        xo[:, active] = np.clip((x[:, active].astype(np.float64) - mu[active]) / sd[active], -10.0, 10.0).astype(np.float32)
        res.append(xo)
    return res[0], res[1], res[2]


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, float(pvals[idx]) * (m - rank)))
        adj[idx] = val
        prev = val
    return [float(x) for x in adj]


def _two_sided_boot_p(draws: np.ndarray) -> float:
    p_lo = float(np.mean(draws <= 0.0))
    p_hi = float(np.mean(draws >= 0.0))
    return float(min(1.0, 2.0 * min(p_lo, p_hi)))


def _eval_stage_arm(preds_by_run, run_keys, labels_dev, offsets_dev, onsets_dev, boot_idx):
    m_by = {mk: {} for mk in C.MAIN_METRICS}
    brier_by = {}
    for r in run_keys:
        pd = preds_by_run[r][1]
        m, _ = B1.per_participant_metrics(pd, labels_dev, offsets_dev, onsets_dev)
        for mk in C.MAIN_METRICS:
            m_by[mk][r] = m[mk]
        npart = len(offsets_dev) - 1
        brier_by[r] = np.array([
            P2C.brier_multiclass(pd[int(offsets_dev[i]):int(offsets_dev[i + 1])], labels_dev[int(offsets_dev[i]):int(offsets_dev[i + 1])])
            for i in range(npart)
        ], dtype=np.float64)

    summary = {}
    part_means = {}
    for mk in C.MAIN_METRICS:
        mat = np.stack([m_by[mk][r] for r in run_keys], axis=0)
        pm = np.mean(mat, axis=0)
        part_means[mk] = pm
        draws = np.mean(pm[boot_idx], axis=1)
        summary[mk] = {
            "mean": float(np.mean(pm)),
            "ci_low": float(np.quantile(draws, 0.025)),
            "ci_high": float(np.quantile(draws, 0.975)),
            "seed_ckpt_spread_sd": float(np.std(np.mean(mat, axis=1))),
        }
    bmat = np.stack([brier_by[r] for r in run_keys], axis=0)
    bpm = np.mean(bmat, axis=0)
    bd = np.mean(bpm[boot_idx], axis=1)
    summary["brier"] = {"mean": float(np.mean(bpm)), "ci_low": float(np.quantile(bd, 0.025)), "ci_high": float(np.quantile(bd, 0.975))}
    return summary, part_means


def _contrast_stage(pm_a, pm_b, boot_idx):
    out = {}
    for mk in C.MAIN_METRICS:
        diff = pm_a[mk] - pm_b[mk]
        draws = np.mean(diff[boot_idx], axis=1)
        out[mk] = {
            "delta": float(np.mean(diff)),
            "ci_low": float(np.quantile(draws, 0.025)),
            "ci_high": float(np.quantile(draws, 0.975)),
            "raw_p": _two_sided_boot_p(draws),
            "pos": int(np.sum(diff > 0)),
            "neg": int(np.sum(diff < 0)),
            "tie": int(np.sum(diff == 0)),
            "participant_min": float(np.min(diff)),
            "participant_median": float(np.median(diff)),
            "participant_max": float(np.max(diff)),
        }
    return out


def run_family(fam: str):
    t0 = time.time()
    C.verify_protocol_3b()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[3b-probe] family={fam} device={device} start", flush=True)

    ids = A1.split_subject_ids()
    labels = {sp: A1.load_concat_labels(sp, ids[sp]) for sp in ("source_train", "validation", "dev_test")}
    offsets = {sp: A1.load_offsets_and_counts(sp, ids[sp])[2] for sp in ("source_train", "validation", "dev_test")}
    onsets = {sp: A1.load_onsets_concat(sp, ids[sp]) for sp in ("source_train", "validation", "dev_test")}
    disc_mod = {sp: A1.load_discontinuity_concat(sp, ids[sp]) for sp in ("source_train", "validation", "dev_test")}
    sigq = {sp: P2B.load_signal_quality_features(sp, ids[sp]) for sp in ("source_train", "validation", "dev_test")}

    # Precompute valid contiguous transition mask (for binary transition task)
    def _trans_valid_label(sp):
        y = labels[sp]
        off = offsets[sp]
        dm = np.any(disc_mod[sp].astype(bool), axis=1)
        valid = np.zeros(len(y), dtype=bool)
        yt = np.zeros(len(y), dtype=np.int64)
        for si in range(len(off) - 1):
            a, b = int(off[si]), int(off[si + 1])
            for t in range(a + 1, b):
                if not dm[t]:
                    valid[t] = True
                    yt[t] = int(y[t] != y[t - 1])
        return valid, yt

    tv_src, yt_src = _trans_valid_label("source_train")
    tv_val, yt_val = _trans_valid_label("validation")
    tv_dev, yt_dev = _trans_valid_label("dev_test")

    run_keys = [(ck, ps) for ck in C.CHECKPOINT_SEEDS for ps in C.PROBE_SEEDS]
    rng_b = np.random.Generator(np.random.PCG64(C.BOOTSTRAP_SEED))
    boot_idx = rng_b.integers(0, len(ids["dev_test"]), size=(C.BOOTSTRAP_REPS, len(ids["dev_test"])))

    out_dir = C.PRIVATE_OUT / "probes" / fam
    out_dir.mkdir(parents=True, exist_ok=True)

    stage_preds = {arm: {} for arm in C.PROBE_ARMS}
    bin_metrics = {task: {arm: [] for arm in C.PROBE_ARMS} for task in ("transition", "recoverable_error", "override_ch", "override_ab")}
    probe_meta = {}
    val_selected_archs = {}

    for ck, ps in run_keys:
        # Check cached stage1 selected arch for this checkpoint
        s1_sum = json.loads((C.PRIVATE_OUT / "predictors" / f"ckpt_{ck}" / "stage1_summary.json").read_text())
        sel_arch = s1_sum["val_selected_arch"]
        val_selected_archs[str(ck)] = sel_arch

        # Load cached 3B features (OOF + final val/dev)
        fz = np.load(C.PRIVATE_OUT / "predictors" / f"ckpt_{ck}" / "features_k8" / f"{sel_arch}_seed_{ps}.npz")

        # Load 2C calibrated experts & 3A OOF B (strictly outer-fold disjoint!)
        cz = np.load(C.TWOC_PRIVATE / "runs" / fam / "calibration" / f"ckpt_{ck}_seed_{ps}.npz")
        cal_oof_C = cz["cal_oof_C"].astype(np.float32)
        cal_oof_H = cz["cal_oof_H"].astype(np.float32)
        cal_oof_mod = cz["cal_oof_mod"].astype(np.float32)
        cal_val_C = cz["cal_val_C"].astype(np.float32)
        cal_val_H = cz["cal_val_H"].astype(np.float32)
        cal_val_mod = cz["cal_val_mod"].astype(np.float32)
        cal_dev_C = cz["cal_dev_C"].astype(np.float32)
        cal_dev_H = cz["cal_dev_H"].astype(np.float32)
        cal_dev_mod = cz["cal_dev_mod"].astype(np.float32)

        bz = np.load(C.TWOC_PRIVATE / "runs" / fam / "cal" / "WAVG" / f"ckpt_{ck}_seed_{ps}" / "predictions.npz")
        az = np.load(C.TWOC_PRIVATE / "runs" / fam / "ablations" / "MG" / "add_dis_conf" / f"ckpt_{ck}_seed_{ps}" / "predictions.npz")
        val_B, dev_B = bz["val_probs"].astype(np.float32), bz["dev_probs"].astype(np.float32)
        val_A, dev_A = az["val_probs"].astype(np.float32), az["dev_probs"].astype(np.float32)

        oof_ba = np.load(C.THREEA_PRIVATE / "runs" / fam / "oof_ba" / f"ckpt_{ck}_seed_{ps}.npz")
        oof_B = oof_ba["oof_B"].astype(np.float32)
        oof_A = oof_ba["oof_A"].astype(np.float32)

        # Build exact 3A fused confidence (61) + 2C dis_conf slice [56:77] (21)
        x2c_src = P2B.build_correction_features(cal_oof_C, cal_oof_H, cal_oof_mod, sigq["source_train"], offsets["source_train"], disc_mod["source_train"])
        x2c_val = P2B.build_correction_features(cal_val_C, cal_val_H, cal_val_mod, sigq["validation"], offsets["validation"], disc_mod["validation"])
        x2c_dev = P2B.build_correction_features(cal_dev_C, cal_dev_H, cal_dev_mod, sigq["dev_test"], offsets["dev_test"], disc_mod["dev_test"])

        # Note: for fused confidence block [0:61], use J=A (MG add_dis_conf), B=WAVG, C=MLP, H=temp expert
        fc_src = P3A.build_selective_features(oof_B, oof_A, cal_oof_C, cal_oof_H, x2c_src[:, 56:77], offsets["source_train"], disc_mod["source_train"])
        fc_val = P3A.build_selective_features(val_B, val_A, cal_val_C, cal_val_H, x2c_val[:, 56:77], offsets["validation"], disc_mod["validation"])
        fc_dev = P3A.build_selective_features(dev_B, dev_A, cal_dev_C, cal_dev_H, x2c_dev[:, 56:77], offsets["dev_test"], disc_mod["dev_test"])

        # Binary labels for tasks 2, 3, 4
        y_rec_s = ((cal_oof_C.argmax(1) == labels["source_train"]) & (cal_oof_H.argmax(1) != labels["source_train"])).astype(np.int64)
        y_rec_v = ((cal_val_C.argmax(1) == labels["validation"]) & (cal_val_H.argmax(1) != labels["validation"])).astype(np.int64)
        y_rec_d = ((cal_dev_C.argmax(1) == labels["dev_test"]) & (cal_dev_H.argmax(1) != labels["dev_test"])).astype(np.int64)

        def _ov_mask_label(pJ, pRef, y):
            prJ, prR = pJ.argmax(1), pRef.argmax(1)
            j_ok = (prJ == y)
            r_ok = (prR == y)
            m = (prJ != prR) & (j_ok ^ r_ok)
            return m, j_ok.astype(np.int64)

        om_ch_s, oy_ch_s = _ov_mask_label(cal_oof_C, cal_oof_H, labels["source_train"])
        om_ch_v, oy_ch_v = _ov_mask_label(cal_val_C, cal_val_H, labels["validation"])
        om_ch_d, oy_ch_d = _ov_mask_label(cal_dev_C, cal_dev_H, labels["dev_test"])

        om_ab_s, oy_ab_s = _ov_mask_label(oof_A, oof_B, labels["source_train"])
        om_ab_v, oy_ab_v = _ov_mask_label(val_A, val_B, labels["validation"])
        om_ab_d, oy_ab_d = _ov_mask_label(dev_A, dev_B, labels["dev_test"])

        probe_meta[f"{ck}_{ps}"] = {}
        for arm in C.PROBE_ARMS:
            xs = C.build_probe_features(fc_src[:, 0:61], fc_src[:, 61:82], fz["oof_diff_norm"], fz["oof_innov"], fz["oof_rel_paired"], fz["oof_rel_shuf"], fz["oof_signed_pca"], arm)
            xv = C.build_probe_features(fc_val[:, 0:61], fc_val[:, 61:82], fz["val_diff_norm"], fz["val_innov"], fz["val_rel_paired"], fz["val_rel_shuf"], fz["val_signed_pca"], arm)
            xd = C.build_probe_features(fc_dev[:, 0:61], fc_dev[:, 61:82], fz["dev_diff_norm"], fz["dev_innov"], fz["dev_rel_paired"], fz["dev_rel_shuf"], fz["dev_signed_pca"], arm)
            xs, xv, xd = _std_arm(xs, xv, xd, arm)

            rdir = out_dir / arm / f"ckpt_{ck}_seed_{ps}"
            rdir.mkdir(parents=True, exist_ok=True)
            pp = rdir / "stage_preds.npz"
            bp = rdir / "bin_metrics.json"
            if pp.is_file() and bp.is_file():
                pz = np.load(pp)
                stage_preds[arm][(ck, ps)] = (pz["val_probs"].astype(np.float32), pz["dev_probs"].astype(np.float32))
                bm_cached = json.loads(bp.read_text())
                for task in bin_metrics:
                    bin_metrics[task][arm].append(bm_cached[task])
                continue

            # Task 1: 5-class sleep stage classification
            m_st, ep_st, vsc_st = _train_stage_probe(
                device, xs, labels["source_train"], xv, labels["validation"], offsets["validation"],
                seed=int(ck) * 1000 + int(ps) * 10 + 1, max_epochs=int(C.PROBE_TRAIN_CFG["max_epochs"]),
            )
            with torch.no_grad():
                pv = F.softmax(m_st(torch.from_numpy(xv).to(device)), dim=-1).cpu().numpy().astype(np.float32)
                pd = F.softmax(m_st(torch.from_numpy(xd).to(device)), dim=-1).cpu().numpy().astype(np.float32)
            torch.save({"state_dict": {k: v.cpu() for k, v in m_st.state_dict().items()}, "selected_epoch": ep_st}, rdir / "stage_model.pt")
            np.savez(pp, val_probs=pv, dev_probs=pd)
            stage_preds[arm][(ck, ps)] = (pv, pd)
            del m_st

            # Tasks 2-4: Binary diagnostic probes
            bm_run = {}
            for tname, (x_t, y_t), (x_v, y_v), (x_d, y_d), toff in (
                ("transition", (xs[tv_src], yt_src[tv_src]), (xv[tv_val], yt_val[tv_val]), (xd[tv_dev], yt_dev[tv_dev]), 2),
                ("recoverable_error", (xs, y_rec_s), (xv, y_rec_v), (xd, y_rec_d), 3),
                ("override_ch", (xs[om_ch_s], oy_ch_s[om_ch_s]), (xv[om_ch_v], oy_ch_v[om_ch_v]), (xd[om_ch_d], oy_ch_d[om_ch_d]), 4),
                ("override_ab", (xs[om_ab_s], oy_ab_s[om_ab_s]), (xv[om_ab_v], oy_ab_v[om_ab_v]), (xd[om_ab_d], oy_ab_d[om_ab_d]), 5),
            ):
                mb, ep_b, vn_b = _train_bin_probe(device, x_t, y_t, x_v, y_v, seed=int(ck) * 1000 + int(ps) * 10 + toff, max_epochs=int(C.PROBE_TRAIN_CFG["max_epochs"]))
                with torch.no_grad():
                    pr_d = torch.sigmoid(mb(torch.from_numpy(x_d).to(device)).squeeze(-1)).cpu().numpy().astype(np.float32)
                bm_run[tname] = C.binary_metrics(y_d, pr_d)
                bm_run[tname]["selected_epoch"] = ep_b
                bin_metrics[tname][arm].append(bm_run[tname])
                del mb
            bp.write_text(json.dumps(_clean(bm_run), indent=2))
            probe_meta[f"{ck}_{ps}"][arm] = {"stage_epoch": ep_st, "stage_val_f1": vsc_st}

        print(f"[3b-probe] {fam} ck={ck} s={ps} done", flush=True)

    # Evaluate stage arms & paired participant bootstrap contrasts
    arm_summaries = {}
    arm_part_means = {}
    for arm in C.PROBE_ARMS:
        s, pm = _eval_stage_arm(stage_preds[arm], run_keys, labels["dev_test"], offsets["dev_test"], onsets["dev_test"], boot_idx)
        arm_summaries[arm] = s
        arm_part_means[arm] = pm
        print(f"[3b-probe] {fam} {arm}: F1={s['primary_subject_macro_f1']['mean']:.4f} NLL={s['nll']['mean']:.4f} FCR={s['false_changes_per_hour']['mean']:.2f}", flush=True)

    contrasts = {}
    for a, b in C.ALL_CONTRASTS:
        contrasts[f"{a}-{b}"] = _contrast_stage(arm_part_means[a], arm_part_means[b], boot_idx)
    # Holm-3 on key mechanism contrasts: F2-F1, F3-F2, F3-F4
    kp = [contrasts[f"{a}-{b}"]["primary_subject_macro_f1"]["raw_p"] for a, b in C.KEY_CONTRASTS]
    kh = _holm(kp)
    for (a, b), hp in zip(C.KEY_CONTRASTS, kh):
        contrasts[f"{a}-{b}"]["primary_subject_macro_f1"]["holm3_p"] = hp

    # Aggregate binary diagnostic probe metrics across 15 runs
    bin_summary = {}
    for task in bin_metrics:
        bin_summary[task] = {}
        for arm in C.PROBE_ARMS:
            ml = bin_metrics[task][arm]
            bin_summary[task][arm] = {
                k: float(np.nanmean([x[k] for x in ml]))
                for k in ("auroc", "auprc", "brier", "nll", "pos_rate", "n")
            }

    out = {
        "schema": "pbneuro3b-family-results-v1",
        "family": fam,
        "val_selected_archs": val_selected_archs,
        "stage_arms": arm_summaries,
        "contrasts": contrasts,
        "binary_probes": bin_summary,
        "elapsed_sec": float(time.time() - t0),
    }
    res_dir = C.PRIVATE_OUT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    res_path = res_dir / f"{fam}_results.json"
    res_path.write_text(json.dumps(_clean(out), indent=2))
    print(f"[3b-probe] {fam} DONE in {time.time() - t0:.1f}s -> {res_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=list(C.EXPERT_FAMILIES))
    args = ap.parse_args()
    run_family(args.family)


if __name__ == "__main__":
    main()
