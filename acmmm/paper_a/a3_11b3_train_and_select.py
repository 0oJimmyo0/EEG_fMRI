"""A3-11B3 Steps 4b–6: 160-config fit-LOSO alpha x PCA grid, B3 models, PCA64 control.

Strictly fold-local standardization and SVD/PCA inside every LOSO fold.
Caches fold decompositions in memory for speed (< 15s for all 160 configs).
ZERO dev access during selection. Preserves exact B1/B2 seeds, optimizer, epochs, gates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
if P not in sys.path:
    sys.path.insert(0, P)

import a3_11b1_train as b1t
import a3_11b2_train_and_diagnose as b2t

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B0 = os.path.join(DATA, "paper_a-a3_11b0")
B2 = os.path.join(DATA, "paper_a-a3_11b2")
B3 = os.path.join(DATA, "paper_a-a3_11b3")
FEAT_B3_PATH = os.path.join(B3, "features", "audio_crops_mean6_9_b3.npz")
CORR_B0_PATH = os.path.join(B2, "features", "corrected_b0_pooled.npz")
CORR_META_PATH = os.path.join(B2, "features", "corrected_metadata.json")
V2_PATH = os.path.join(B0, "grid_pilot_blocks_v2.json")
RUNS_B3 = os.path.join(B3, "runs")
PROTO_PATH = os.path.join(P, "A3_11B3_FROZEN_PROTOCOL.json")

CROPS = ["strict_0ms", "real_pre100ms", "real_pre200ms", "zero_pre200ms"]
CROP_PREF = ["strict_0ms", "zero_pre200ms", "real_pre100ms", "real_pre200ms"]
POOLINGS = ["mean", "4bin"]
POOL_DIM = {"mean": 768, "4bin": 3072}
ALPHAS = [100.0, 1000.0, 10000.0, 100000.0, 1000000.0]
PCA_DIMS = [None, 32, 64, 128]
SEEDS = [42, 1027, 3407, 67, 666]
TARGETS = ["cmd_mismatch", "col_mismatch"]
CMDS = ["bin", "lay", "place", "set"]
COLS = ["blue", "green", "red", "white"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fit_fold_decomp(X_tr: np.ndarray, X_va: np.ndarray):
    """Standardize fold-locally and compute thin SVD of Z_tr for cached PCA/Ridge."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Z_tr = ((X_tr - mu) / sd).astype(np.float64)
    Z_va = ((X_va - mu) / sd).astype(np.float64)
    U, S, Vt = np.linalg.svd(Z_tr, full_matrices=False)
    # Scores in PC space: T_tr = U * S, T_va = Z_va @ Vt.T
    T_tr = U * S[None, :]
    T_va = Z_va @ Vt.T
    return T_tr, T_va, S


def ridge_from_svd(T_tr: np.ndarray, T_va: np.ndarray, S: np.ndarray, y_tr: np.ndarray, alpha: float, pca_k: int | None) -> np.ndarray:
    """Exact closed-form Ridge in PC basis (orthogonal -> diagonal solve, instant!)."""
    if pca_k is not None:
        Ttr = T_tr[:, :pca_k]
        Tva = T_va[:, :pca_k]
        sk = S[:pca_k]
    else:
        Ttr = T_tr
        Tva = T_va
        sk = S
    Y = np.eye(4, dtype=np.float64)[y_tr]
    ym = Y.mean(axis=0, keepdims=True)
    Yc = Y - ym
    # In orthogonal PC basis, (T^T T + alpha I) = diag(sk^2 + alpha)
    coef = (Ttr.T @ Yc) / (sk[:, None] ** 2 + alpha)
    scores = Tva @ coef + ym
    return scores.argmax(axis=1)


def apply_fit_only_pca(X_fit: np.ndarray, X_all: np.ndarray, pca_k: int | None) -> np.ndarray:
    """Fit standardization + PCA strictly on fit rows; transform all rows."""
    mu = X_fit.mean(axis=0, keepdims=True)
    sd = X_fit.std(axis=0, keepdims=True) + 1e-6
    Z_fit = ((X_fit - mu) / sd).astype(np.float64)
    Z_all = ((X_all - mu) / sd).astype(np.float64)
    if pca_k is None:
        return Z_all.astype(np.float32)
    _, _, Vt = np.linalg.svd(Z_fit, full_matrices=False)
    return (Z_all @ Vt[:pca_k].T).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    os.makedirs(RUNS_B3, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    v2 = json.load(open(V2_PATH))
    cb0 = np.load(CORR_B0_PATH, allow_pickle=False)
    fb3 = np.load(FEAT_B3_PATH, allow_pickle=False)
    cmeta = json.load(open(CORR_META_PATH))
    b2_rcpt = json.load(open(os.path.join(R, "A3_11B2_TRAIN_RECEIPT.json")))

    roles_arr = cb0["roles"]
    spks_arr = cb0["spks"]
    codes_arr = cb0["codes"]
    fit_mask = np.array([str(r) == "fit" for r in roles_arr])
    fit_spks = spks_arr[fit_mask]
    uniq_spks = sorted(set(str(s) for s in fit_spks), key=lambda s: int(s[1:]))
    feat_idx = {(str(s), str(c)): i for i, (s, c) in enumerate(zip(spks_arr, codes_arr))}
    rec_meta_map = {(m["spk"], m["code"]): m for m in cmeta}
    raw_media = {(r["spk"], r["code"]): r for r in v2["pilot_recordings"].values()}

    y_cmd_fit = np.array([CMDS.index(raw_media[(str(s), str(c))]["cmd"]) for s, c in zip(spks_arr, codes_arr)], dtype=np.int64)[fit_mask]
    y_col_fit = np.array([COLS.index(raw_media[(str(s), str(c))]["col"]) for s, c in zip(spks_arr, codes_arr)], dtype=np.int64)[fit_mask]

    fit_sup = b1t.build_ordered_supports(v2["fit_blocks"], raw_media, rec_meta_map, feat_idx)
    dev_sup = b1t.build_ordered_supports(v2["dev_blocks"], raw_media, rec_meta_map, feat_idx)

    # Step 4b: 160-config fit-only LOSO grid with cached per-fold SVDs
    cv_table = []
    for cn in CROPS:
        for pm in POOLINGS:
            X_fit = fb3[f"{cn}__{pm}"][fit_mask]
            # Cache 6 fold SVDs
            folds = []
            for sp in uniq_spks:
                vm = np.array([str(x) == sp for x in fit_spks])
                tm = ~vm
                Ttr, Tva, S = fit_fold_decomp(X_fit[tm], X_fit[vm])
                folds.append((Ttr, Tva, S, y_cmd_fit[tm], y_cmd_fit[vm], y_col_fit[tm], y_col_fit[vm]))
            for pca_k in PCA_DIMS:
                eff_dim = POOL_DIM[pm] if pca_k is None else int(pca_k)
                for alpha in ALPHAS:
                    c_accs, k_accs = [], []
                    for Ttr, Tva, S, yct, ycv, ykt, ykv in folds:
                        c_accs.append(float(np.mean(ridge_from_svd(Ttr, Tva, S, yct, alpha, pca_k) == ycv)))
                        k_accs.append(float(np.mean(ridge_from_svd(Ttr, Tva, S, ykt, alpha, pca_k) == ykv)))
                    ca = float(np.mean(c_accs))
                    ka = float(np.mean(k_accs))
                    cv_table.append({
                        "crop": cn,
                        "pooling": pm,
                        "pca": "none" if pca_k is None else int(pca_k),
                        "eff_dim": eff_dim,
                        "alpha": alpha,
                        "loso_cmd_acc": ca,
                        "loso_col_acc": ka,
                        "loso_mean_acc": 0.5 * (ca + ka),
                        "loso_min_acc": min(ca, ka),
                    })
    assert len(cv_table) == 160

    # Frozen tie-break: higher mean, higher min, smaller eff_dim, larger alpha, CROP_PREF, POOLINGS
    best = max(
        cv_table,
        key=lambda r: (
            round(r["loso_mean_acc"], 12),
            round(r["loso_min_acc"], 12),
            -r["eff_dim"],
            r["alpha"],
            -CROP_PREF.index(r["crop"]),
            -POOLINGS.index(r["pooling"]),
        ),
    )
    print(f"B3 FIT-ONLY LOSO SELECTED: crop={best['crop']} pool={best['pooling']} pca={best['pca']} alpha={best['alpha']} (cmd={best['loso_cmd_acc']:.4f}, col={best['loso_col_acc']:.4f}, mean={best['loso_mean_acc']:.4f})", flush=True)

    # Step 6: Run selected B3 config + fixed B2 strict_0ms mean6_9_4bin PCA64 control
    seeds = [42] if args.replay else SEEDS
    saved_logits = {}

    sel_pca_k = None if best["pca"] == "none" else int(best["pca"])
    A_sel_raw = fb3[f"{best['crop']}__{best['pooling']}"]
    A_sel = apply_fit_only_pca(A_sel_raw[fit_mask], A_sel_raw, sel_pca_k)
    V_unch = cb0["video_mean"].astype(np.float32)

    b3_sel_res = b2t.run_suite(
        A_sel, V_unch, fit_mask, fit_sup, dev_sup, raw_media, spks_arr, codes_arr, device, seeds, "b3_sel", saved_logits
    )

    # Fixed PCA64 control on B2 strict_0ms mean6_9_4bin (isolates dimensionality!)
    A_ctrl_raw = fb3["strict_0ms__4bin"]
    A_ctrl = apply_fit_only_pca(A_ctrl_raw[fit_mask], A_ctrl_raw, 64)
    b3_pca64_res = b2t.run_suite(
        A_ctrl, V_unch, fit_mask, fit_sup, dev_sup, raw_media, spks_arr, codes_arr, device, seeds, "b3_pca64", saved_logits
    )

    # Timing & nuisance controls (identical to B2)
    t_mu, t_sd = fit_sup["timing"].mean(0), fit_sup["timing"].std(0) + 1e-6
    n_mu, n_sd = fit_sup["nuisance"].mean(0), fit_sup["nuisance"].std(0) + 1e-6
    t_tr, t_dv = ((fit_sup["timing"] - t_mu) / t_sd).astype(np.float32), ((dev_sup["timing"] - t_mu) / t_sd).astype(np.float32)
    n_tr, n_dv = ((fit_sup["nuisance"] - n_mu) / n_sd).astype(np.float32), ((dev_sup["nuisance"] - n_mu) / n_sd).astype(np.float32)
    controls = {}
    for target in TARGETS:
        y_tr_t = torch.from_numpy(fit_sup[target]).to(device)
        controls[target] = {}
        for pname, xtr_np, xdv_np in (("timing_only", t_tr, t_dv), ("nuisance_only", n_tr, n_dv)):
            xt_tr, xt_dv = torch.from_numpy(xtr_np).to(device), torch.from_numpy(xdv_np).to(device)
            aucs, us = [], []
            for seed in seeds:
                b1t.set_seed(seed)
                pr = nn.Linear(xt_tr.shape[1], 2).to(device)
                opt = torch.optim.AdamW(pr.parameters(), lr=0.01, weight_decay=1e-4, fused=(device.type == "cuda"))
                for _ in range(100):
                    opt.zero_grad(set_to_none=True)
                    F.cross_entropy(pr(xt_tr), y_tr_t).backward()
                    opt.step()
                with torch.no_grad():
                    dv_s = (pr(xt_dv)[:, 1] - pr(xt_dv)[:, 0]).cpu().numpy()
                m, _ = b1t.speaker_macro_metrics(dev_sup[target], dv_s, dev_sup["spk"])
                aucs.append(m["auroc"]); us.append(m["u"])
                saved_logits[f"{pname}__{target}__seed{seed}__dv"] = dv_s
            controls[target][pname] = {"dev_auroc": float(np.mean(aucs)), "dev_u": float(np.mean(us)), "flag_gt_060": float(np.mean(aucs)) > 0.60}

    if args.replay:
        full = np.load(os.path.join(RUNS_B3, "all_logits_b3_private.npz"), allow_pickle=False)
        max_d = max(float(np.max(np.abs(full[k] - arr))) for k, arr in saved_logits.items())
        json.dump({"replay_n_arrays": len(saved_logits), "max_abs_diff": max_d}, open(os.path.join(R, "A3_11B3_TRAIN_REPLAY_RECEIPT.json"), "w"), indent=2)
        print(f"B3 TRAIN REPLAY max_abs_diff={max_d:.3e}")
        return

    logits_path = os.path.join(RUNS_B3, "all_logits_b3_private.npz")
    np.savez_compressed(
        logits_path,
        dev_spk=dev_sup["spk"],
        dev_cmd_mismatch=dev_sup["cmd_mismatch"],
        dev_col_mismatch=dev_sup["col_mismatch"],
        **saved_logits,
    )

    # Deltas vs B2 selected model (mean6_9_4bin strict_0ms, no PCA)
    deltas_vs_b2 = {}
    for t in TARGETS:
        deltas_vs_b2[t] = {
            arm: {
                "b3_sel_minus_b2_auroc": b3_sel_res["primary"][t][arm]["dev_auroc"] - b2_rcpt["b2_selected_models"]["primary"][t][arm]["dev_auroc"],
                "b3_pca64_minus_b2_auroc": b3_pca64_res["primary"][t][arm]["dev_auroc"] - b2_rcpt["b2_selected_models"]["primary"][t][arm]["dev_auroc"],
                "b3_sel_minus_b2_u": b3_sel_res["primary"][t][arm]["dev_u"] - b2_rcpt["b2_selected_models"]["primary"][t][arm]["dev_u"],
                "b3_pca64_minus_b2_u": b3_pca64_res["primary"][t][arm]["dev_u"] - b2_rcpt["b2_selected_models"]["primary"][t][arm]["dev_u"],
            }
            for arm in ("AUDIO_ONLY", "VIDEO_ONLY", "ADD2", "FUSE2")
        }

    receipt = {
        "schema_version": "paper_a_a3_11b3_train_receipt_v1",
        "status": "A3_11B3_TRAIN_COMPLETE",
        "date": "2026-12-29",
        "device": str(device),
        "elapsed_s": round(time.time() - t0, 2),
        "peak_gpu_mib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if torch.cuda.is_available() else 0.0,
        "protocol_sha256": sha256_file(PROTO_PATH),
        "private_logits_sha256": sha256_file(logits_path),
        "selected_config": best,
        "loso_cv_table_160": cv_table,
        "b3_selected_models": b3_sel_res,
        "b3_pca64_control_models": b3_pca64_res,
        "deltas_vs_b2": deltas_vs_b2,
        "timing_and_nuisance_controls": controls,
    }
    out_rcpt = os.path.join(R, "A3_11B3_TRAIN_RECEIPT.json")
    with open(out_rcpt, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"Wrote {out_rcpt} (elapsed={receipt['elapsed_s']}s)")
    for label, res in (("B3_SEL", b3_sel_res), ("B3_PCA64", b3_pca64_res)):
        for t in TARGETS:
            f2 = res["primary"][t]["FUSE2"]
            a2 = res["primary"][t]["ADD2"]
            g = res["gates"][t]
            print(f"  [{label} {t}] FUSE2 AUROC={f2['dev_auroc']:.4f} U={f2['dev_u']:+.4f} | ADD2={a2['dev_auroc']:.4f} | d={f2['dev_auroc']-a2['dev_auroc']:+.4f} | PASS={g['primary_pass']}")


if __name__ == "__main__":
    main()
