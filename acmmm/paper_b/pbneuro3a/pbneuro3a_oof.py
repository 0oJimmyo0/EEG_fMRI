#!/usr/bin/env python3
"""PB-NEURO-3A Part 2: Leakage-safe outer 3-fold OOF predictions for B(WAVG), A(add_dis_conf), C, H.

Reuses 2C's verified outer 3-fold nested expert logits (each fold trained on 60 outer_train
with 45/15 inner early stopping; ZERO outer-held-out labels).
Inside each outer fold f in {0, 1, 2}, fits STRICTLY on outer_train (fold_id != f):
  1. Scalar temperature scaling T_{expert, f} for C, H, and 4 modality heads
  2. Static WAVG alpha_f (grid 0:0.05:1 on outer_train primary macro-F1)
  3. Adaptive gate A_f (MG add_dis_conf, inner 45/15 early stop -> outer_train 60 refit)
Predicts outer OOF probabilities on outer_val (fold_id == f).
Final validation/dev predictions for B, A, C, H are reused directly from 2C and parity-verified.
"""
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
import pbneuro3a_common as S  # noqa: E402
import pbneuro2c_common as P2C  # noqa: E402
import pbneuro2b_common as P2B  # noqa: E402
import pbneuro1b_common as B  # noqa: E402
import pbneuro1a_common as A  # noqa: E402


def _train_disconf_gate(device, x_tr_t, pC_tr_t, pH_tr_t, y_tr_t,
                        seed: int, epochs: int,
                        x_ev_t=None, pC_ev_np=None, pH_ev_np=None,
                        labels_ev_all=None, ev_idx=None, offsets_all=None,
                        select_on_ev: bool = False):
    bs = int(P2C.CORR_TRAIN_CFG["batch_size"])
    clip = float(P2C.CORR_TRAIN_CFG["prob_clip"])
    n_tr = int(x_tr_t.shape[0])
    torch.manual_seed(int(seed))
    model = P2B.CorrectionGate().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(P2C.CORR_TRAIN_CFG["lr"]),
                            betas=tuple(P2C.CORR_TRAIN_CFG["betas"]), eps=float(P2C.CORR_TRAIN_CFG["eps"]),
                            weight_decay=float(P2C.CORR_TRAIN_CFG["weight_decay"]))
    pC_y = pC_tr_t.gather(1, y_tr_t.unsqueeze(1)).squeeze(1)
    pH_y = pH_tr_t.gather(1, y_tr_t.unsqueeze(1)).squeeze(1)
    best_sc = -1.0
    best_ep = epochs
    best_st = None
    pos_map = None
    if select_on_ev:
        pos_map = {int(g): p for p, g in enumerate(ev_idx)}
    for ep in range(1, epochs + 1):
        rng = np.random.Generator(np.random.PCG64(int(seed) * 1000 + ep))
        perm = rng.permutation(n_tr).astype(np.int64)
        model.train()
        for start in range(0, n_tr, bs):
            idx = torch.from_numpy(perm[start:start + bs]).to(device)
            alpha, _ = model(x_tr_t[idx])
            pm = ((1.0 - alpha) * pH_y[idx] + alpha * pC_y[idx]).clamp(min=clip, max=1.0)
            loss = -torch.log(pm).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if select_on_ev:
            model.eval()
            with torch.no_grad():
                av = model(x_ev_t)[0].detach().cpu().numpy().astype(np.float32)
            p_ev = P2B.mixture_probs_np(pC_ev_np, pH_ev_np, av)
            pred = p_ev.argmax(1).astype(np.int64)
            vals = []
            for si in range(len(offsets_all) - 1):
                a, b = int(offsets_all[si]), int(offsets_all[si + 1])
                if a in pos_map:
                    p0 = pos_map[a]
                    p1 = p0 + (b - a)
                    vals.append(A.subject_metrics_bundle(labels_ev_all[a:b], pred[p0:p1], p_ev[p0:p1])["primary_subject_macro_f1"])
            sc = float(np.mean(vals))
            if sc > best_sc:
                best_sc = sc
                best_ep = int(ep)
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if select_on_ev:
        model.load_state_dict(best_st, strict=True)
    else:
        best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.eval()
    return model, best_st, int(best_ep), float(best_sc)


def _select_wavg_subset(pC, pH, labels_all, sub_idx, offsets_all):
    pos_map = {int(g): p for p, g in enumerate(sub_idx)}
    groups = [(a, b, pos_map[a], pos_map[a] + (b - a))
              for si in range(len(offsets_all) - 1)
              for a, b in ((int(offsets_all[si]), int(offsets_all[si + 1])),) if a in pos_map]
    best_sc = -1.0
    best_a = 0.5
    for alpha in P2C.WAVG_ALPHA_GRID:
        p = (1.0 - alpha) * pH + alpha * pC
        pred = p.argmax(1).astype(np.int64)
        sc = float(np.mean([A.subject_metrics_bundle(labels_all[a:b], pred[p0:p1], p[p0:p1])["primary_subject_macro_f1"]
                            for a, b, p0, p1 in groups]))
        if sc > best_sc + 1e-15 or (abs(sc - best_sc) <= 1e-15 and (abs(alpha - 0.5), alpha) < (abs(best_a - 0.5), best_a)):
            best_sc = sc
            best_a = float(alpha)
    return best_a, best_sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "PB_NEURO3A_PROTOCOL_FROZEN.json"))
    ap.add_argument("--family", required=True, choices=["GRU", "TCN"])
    args = ap.parse_args()
    t0 = time.time()
    fam = args.family
    S.verify_protocol_3a(Path(args.protocol))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    ids = A.split_subject_ids()
    off_src = A.load_offsets_and_counts("source_train", ids["source_train"])[2]
    labels_src = A.load_concat_labels("source_train", ids["source_train"]).astype(np.int64)
    disc_src = A.load_discontinuity_concat("source_train", ids["source_train"])
    sigq_src = P2B.load_signal_quality_concat("source_train", ids["source_train"])
    _, nested = P2C.make_nested_folds(ids["source_train"])
    Ns = len(labels_src)

    out_dir = S.PRIVATE_OUT / "oof" / fam
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_all = {}

    for ck in S.CHECKPOINT_SEEDS:
        for ps in S.PROBE_SEEDS:
            out_path = out_dir / f"ckpt_{ck}_seed_{ps}.npz"
            if out_path.is_file():
                continue
            tb = time.time()
            lz = dict(np.load(S.TWOC_PRIVATE / "experts" / f"ckpt_{ck}" / f"probe_seed_{ps}" / "expert_logits.npz"))
            fold_id = lz["fold_id"]
            lC = lz["oof_logits_C"]
            lH = lz[f"oof_logits_{fam}"]
            lM = lz["oof_logits_mod"]

            oof_C = np.zeros((Ns, 5), dtype=np.float32)
            oof_H = np.zeros((Ns, 5), dtype=np.float32)
            oof_B = np.zeros((Ns, 5), dtype=np.float32)
            oof_A = np.zeros((Ns, 5), dtype=np.float32)
            oof_M = np.zeros((Ns, 4, 5), dtype=np.float32)
            fold_info = {}

            for f in range(S.NUM_FOLDS):
                out_tr = np.flatnonzero(fold_id != f).astype(np.int64)
                out_va = np.flatnonzero(fold_id == f).astype(np.int64)
                in_tr = P2C.epoch_mask_for_subjects(ids["source_train"], off_src, nested[f]["inner_train"])
                in_va = P2C.epoch_mask_for_subjects(ids["source_train"], off_src, nested[f]["inner_val"])

                # 1. Outer-train-only temperature scaling (ZERO outer_val labels!)
                tC = P2C.fit_temperature_nll(lC[out_tr], labels_src[out_tr])
                tH = P2C.fit_temperature_nll(lH[out_tr], labels_src[out_tr])
                pC_all = P2C.softmax_scaled(lC, tC)
                pH_all = P2C.softmax_scaled(lH, tH)
                pM_all = np.zeros((Ns, 4, 5), dtype=np.float32)
                tM = []
                for mi in range(4):
                    tm = P2C.fit_temperature_nll(lM[out_tr, mi], labels_src[out_tr])
                    tM.append(float(tm))
                    pM_all[:, mi] = P2C.softmax_scaled(lM[:, mi], tm)

                oof_C[out_va] = pC_all[out_va]
                oof_H[out_va] = pH_all[out_va]
                oof_M[out_va] = pM_all[out_va]

                # 2. Outer-train-only WAVG static alpha
                wa_f, wa_sc = _select_wavg_subset(pC_all[out_tr], pH_all[out_tr], labels_src, out_tr, off_src)
                oof_B[out_va] = ((1.0 - wa_f) * pH_all[out_va] + wa_f * pC_all[out_va]).astype(np.float32)

                # 3. Outer-train-only adaptive gate A_f (MG add_dis_conf) with inner 45/15 early stop
                xf_full = P2B.build_correction_features(pC_all, pH_all, pM_all, sigq_src, off_src, disc_src)
                x_dc = P2C.apply_ablation_mask(xf_full, pC_all, pH_all, pM_all, "add_dis_conf")
                sd = int(ps) * 10 + f
                x_in_tr = torch.from_numpy(x_dc[in_tr]).to(device)
                x_in_va = torch.from_numpy(x_dc[in_va]).to(device)
                _, _, sel_ep, sel_sc = _train_disconf_gate(
                    device, x_in_tr,
                    torch.from_numpy(pC_all[in_tr]).to(device),
                    torch.from_numpy(pH_all[in_tr]).to(device),
                    torch.from_numpy(labels_src[in_tr]).to(device),
                    seed=sd, epochs=int(P2C.CORR_TRAIN_CFG["max_epochs"]),
                    x_ev_t=x_in_va, pC_ev_np=pC_all[in_va], pH_ev_np=pH_all[in_va],
                    labels_ev_all=labels_src, ev_idx=in_va, offsets_all=off_src,
                    select_on_ev=True,
                )
                # Refit on full outer_train (60 subjects) for sel_ep epochs
                x_out_tr = torch.from_numpy(x_dc[out_tr]).to(device)
                x_out_va = torch.from_numpy(x_dc[out_va]).to(device)
                m_ref, _, _, _ = _train_disconf_gate(
                    device, x_out_tr,
                    torch.from_numpy(pC_all[out_tr]).to(device),
                    torch.from_numpy(pH_all[out_tr]).to(device),
                    torch.from_numpy(labels_src[out_tr]).to(device),
                    seed=sd, epochs=sel_ep, select_on_ev=False,
                )
                with torch.no_grad():
                    a_va = m_ref(x_out_va)[0].detach().cpu().numpy().astype(np.float32)
                oof_A[out_va] = P2B.mixture_probs_np(pC_all[out_va], pH_all[out_va], a_va)
                fold_info[str(f)] = {"tC": float(tC), "tH": float(tH), "tM": tM,
                                     "wavg_alpha": float(wa_f), "wavg_sc": float(wa_sc),
                                     "A_sel_ep": int(sel_ep), "A_inner_f1": float(sel_sc)}
                del x_in_tr, x_in_va, x_out_tr, x_out_va, m_ref

            tmp = out_dir / f"ckpt_{ck}_seed_{ps}.tmp.npz"
            np.savez(tmp, fold_id=fold_id, oof_C=oof_C, oof_H=oof_H, oof_B=oof_B, oof_A=oof_A, oof_M=oof_M)
            tmp.replace(out_path)
            meta_all[f"{ck}_{ps}"] = fold_info
            print(f"[3a-oof {fam} ck{ck} s{ps}] done ({time.time()-tb:.1f}s) wavg={[round(fold_info[str(f)]['wavg_alpha'],2) for f in range(3)]}", flush=True)

    (out_dir / "oof_meta.json").write_text(json.dumps(meta_all, indent=2))
    print(json.dumps({"status": "OOF_COMPLETE", "family": fam, "elapsed_s": float(time.time() - t0)}, indent=2))


if __name__ == "__main__":
    main()
