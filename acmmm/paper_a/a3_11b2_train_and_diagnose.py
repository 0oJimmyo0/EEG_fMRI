"""A3-11B2 Steps 1b, 3, 4, 5 — Corrected B1 replay, 6-fit LOSO CV, diagnostics, B2 models.

Preserves B0/B1 unmodified. Saves private logits/arrays strictly under acmmm-data/paper_a-a3_11b2/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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

import a3_8b_core as C8
import a3_11b1_train as b1t

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B0 = os.path.join(DATA, "paper_a-a3_11b0")
B2 = os.path.join(DATA, "paper_a-a3_11b2")
FEAT_B2 = os.path.join(B2, "features")
RUNS_B2 = os.path.join(B2, "runs")

PROTO_PATH = os.path.join(P, "A3_11B2_FROZEN_PROTOCOL.json")
V2_PATH = os.path.join(B0, "grid_pilot_blocks_v2.json")
CORR_B0_PATH = os.path.join(FEAT_B2, "corrected_b0_pooled.npz")
LAYERS_B2_PATH = os.path.join(FEAT_B2, "audio_layers_b2.npz")
CORR_META_PATH = os.path.join(FEAT_B2, "corrected_metadata.json")
B1_RCPT_PATH = os.path.join(R, "A3_11B1_TRAIN_RECEIPT.json")

LAYERS = ["L3", "L6", "L9", "L12", "mean6_9"]
LAYER_PREF = ["mean6_9", "L9", "L6", "L12", "L3"]
POOLINGS = ["mean", "2bin", "4bin"]
POOL_DIM = {"mean": 768, "2bin": 1536, "4bin": 3072}
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]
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


class AsymArmModel(nn.Module):
    """Exact a3_8b_core ADD2/FUSE2 with asymmetric stream input dims (zero padding leakage)."""

    def __init__(self, arm: str, d_v: int, d_a: int, h: int = 64):
        super().__init__()
        self.arm = arm
        self.e_v = C8.Encoder(d_v, h)
        self.e_a = C8.Encoder(d_a, h)
        if arm == "ADD2":
            self.q_v = nn.Linear(h, 2)
            self.q_a = nn.Linear(h, 2)
        elif arm == "FUSE2":
            self.trunk = nn.Linear(2 * h, h)
            self.head = nn.Linear(h, 2)
        else:
            raise ValueError(arm)

    def forward(self, x_v, x_a):
        z_v = self.e_v(x_v)
        z_a = self.e_a(x_a)
        if self.arm == "ADD2":
            return self.q_v(z_v) + self.q_a(z_a)
        return self.head(F.gelu(self.trunk(torch.cat([z_v, z_a], dim=-1))))


def make_asym_model(arm: str, d_v: int, d_a: int, h: int = 64) -> nn.Module:
    if arm in ("ADD2", "FUSE2"):
        return AsymArmModel(arm, d_v=d_v, d_a=d_a, h=h)
    if arm == "AUDIO_ONLY":
        class AOnly(nn.Module):
            def __init__(self):
                super().__init__()
                self.e_a = C8.Encoder(d_a, h)
                self.q_a = nn.Linear(h, 2)
            def forward(self, x_v, x_a):
                return self.q_a(self.e_a(x_a))
        return AOnly()
    if arm == "VIDEO_ONLY":
        class VOnly(nn.Module):
            def __init__(self):
                super().__init__()
                self.e_v = C8.Encoder(d_v, h)
                self.q_v = nn.Linear(h, 2)
            def forward(self, x_v, x_a):
                return self.q_v(self.e_v(x_v))
        return VOnly()
    raise ValueError(arm)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def ridge_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, alpha: float, n_classes: int = 4) -> np.ndarray:
    """Closed-form L2-regularized one-vs-rest Ridge with unpenalized intercept & fold-local std.

    Objective: min_{W, b} ||X_std W + 1 b^T - Y||_F^2 + alpha * ||W||_F^2
    Uses dual Woodbury identity when n_tr < d (exact, fast for d in {768, 1536, 3072}).
    """
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Z_tr = ((X_tr - mu) / sd).astype(np.float64)
    Z_va = ((X_va - mu) / sd).astype(np.float64)
    Y = np.eye(n_classes, dtype=np.float64)[y_tr]
    y_mu = Y.mean(axis=0, keepdims=True)
    Yc = Y - y_mu
    n, d = Z_tr.shape
    if n < d:
        # Dual: W = Z^T (Z Z^T + alpha I)^{-1} Yc
        K = Z_tr @ Z_tr.T + alpha * np.eye(n, dtype=np.float64)
        dual = np.linalg.solve(K, Yc)
        scores = (Z_va @ Z_tr.T) @ dual + y_mu
    else:
        # Primal: W = (Z^T Z + alpha I)^{-1} Z^T Yc
        A = Z_tr.T @ Z_tr + alpha * np.eye(d, dtype=np.float64)
        W = np.linalg.solve(A, Z_tr.T @ Yc)
        scores = Z_va @ W + y_mu
    return scores.argmax(axis=1)


def loso_ridge_acc(X_fit: np.ndarray, y_fit: np.ndarray, spks_fit: np.ndarray, alpha: float) -> float:
    uniq_spks = sorted(set(str(s) for s in spks_fit), key=lambda s: int(s[1:]))
    accs = []
    for sp in uniq_spks:
        va_m = np.array([str(x) == sp for x in spks_fit])
        tr_m = ~va_m
        pred = ridge_predict(X_fit[tr_m], y_fit[tr_m], X_fit[va_m], alpha)
        accs.append(float(np.mean(pred == y_fit[va_m])))
    return float(np.mean(accs))


def within_speaker_5fold_ridge_acc(X_fit: np.ndarray, y_fit: np.ndarray, spks_fit: np.ndarray, alpha: float) -> float:
    """5-fold recording-disjoint within-speaker CV (deterministic split by sorted index)."""
    uniq_spks = sorted(set(str(s) for s in spks_fit), key=lambda s: int(s[1:]))
    spk_accs = []
    for sp in uniq_spks:
        idx = np.where(np.array([str(x) == sp for x in spks_fit]))[0]
        rng = np.random.default_rng(42 + int(sp[1:]))
        perm = rng.permutation(idx)
        folds = np.array_split(perm, 5)
        f_accs = []
        for fi in range(5):
            va_idx = folds[fi]
            tr_idx = np.concatenate([folds[j] for j in range(5) if j != fi])
            pred = ridge_predict(X_fit[tr_idx], y_fit[tr_idx], X_fit[va_idx], alpha)
            f_accs.append(float(np.mean(pred == y_fit[va_idx])))
        spk_accs.append(float(np.mean(f_accs)))
    return float(np.mean(spk_accs))


def train_asym_pair(
    arm: str,
    xv_tr: torch.Tensor,
    xa_tr: torch.Tensor,
    y_tr: torch.Tensor,
    xv_dv: torch.Tensor,
    xa_dv: torch.Tensor,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, int]:
    b1t.set_seed(seed)
    model = make_asym_model(arm, d_v=int(xv_tr.shape[1]), d_a=int(xa_tr.shape[1]), h=64).to(device)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4, fused=(device.type == "cuda"))
    model.train()
    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xv_tr, xa_tr), y_tr)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        tr_l = model(xv_tr, xa_tr)
        dv_l = model(xv_dv, xa_dv)
        tr_s = (tr_l[:, 1] - tr_l[:, 0]).cpu().numpy().astype(np.float64)
        dv_s = (dv_l[:, 1] - dv_l[:, 0]).cpu().numpy().astype(np.float64)
    return tr_s, dv_s, n_params


def run_suite(
    A_raw: np.ndarray,
    V_raw: np.ndarray,
    fit_mask: np.ndarray,
    fit_sup: dict,
    dev_sup: dict,
    raw_media: dict,
    spks_arr: np.ndarray,
    codes_arr: np.ndarray,
    device: torch.device,
    seeds: list[int],
    prefix: str,
    saved_logits: dict,
) -> dict:
    # Fit-only standardization
    mu_a, sd_a = A_raw[fit_mask].mean(0), A_raw[fit_mask].std(0) + 1e-6
    mu_v, sd_v = V_raw[fit_mask].mean(0), V_raw[fit_mask].std(0) + 1e-6
    A_std = ((A_raw - mu_a) / sd_a).astype(np.float32)
    V_std = ((V_raw - mu_v) / sd_v).astype(np.float32)

    xa_tr = torch.from_numpy(A_std[fit_sup["a_idx"]]).to(device)
    xv_tr = torch.from_numpy(V_std[fit_sup["v_idx"]]).to(device)
    xa_dv = torch.from_numpy(A_std[dev_sup["a_idx"]]).to(device)
    xv_dv = torch.from_numpy(V_std[dev_sup["v_idx"]]).to(device)

    fit_rec_idx = np.where(fit_mask)[0]
    dev_rec_idx = np.where(~fit_mask)[0]
    ya_cmd_tr = torch.tensor([CMDS.index(raw_media[(str(spks_arr[i]), str(codes_arr[i]))]["cmd"]) for i in fit_rec_idx], device=device)
    ya_col_tr = torch.tensor([COLS.index(raw_media[(str(spks_arr[i]), str(codes_arr[i]))]["col"]) for i in fit_rec_idx], device=device)
    ya_cmd_dv = np.array([CMDS.index(raw_media[(str(spks_arr[i]), str(codes_arr[i]))]["cmd"]) for i in dev_rec_idx])
    ya_col_dv = np.array([COLS.index(raw_media[(str(spks_arr[i]), str(codes_arr[i]))]["col"]) for i in dev_rec_idx])
    xa_rec_tr = torch.from_numpy(A_std[fit_rec_idx]).to(device)
    xa_rec_dv = torch.from_numpy(A_std[dev_rec_idx]).to(device)
    xv_rec_tr = torch.from_numpy(V_std[fit_rec_idx]).to(device)
    xv_rec_dv = torch.from_numpy(V_std[dev_rec_idx]).to(device)

    fit_pos = {int(ri): p for p, ri in enumerate(fit_rec_idx)}
    dev_pos = {int(ri): p for p, ri in enumerate(dev_rec_idx)}
    fa_pos = np.array([fit_pos[int(i)] for i in fit_sup["a_idx"]])
    fv_pos = np.array([fit_pos[int(i)] for i in fit_sup["v_idx"]])
    da_pos = np.array([dev_pos[int(i)] for i in dev_sup["a_idx"]])
    dv_pos = np.array([dev_pos[int(i)] for i in dev_sup["v_idx"]])

    out = {"primary": {}, "param_counts": {}, "gates": {}, "word_classifiers": {}, "posterior_matching": {}}
    for target in TARGETS:
        y_tr_np = fit_sup[target]
        y_dv_np = dev_sup[target]
        y_tr_t = torch.from_numpy(y_tr_np).to(device)
        out["primary"][target] = {}
        for arm in ("AUDIO_ONLY", "VIDEO_ONLY", "ADD2", "FUSE2"):
            srows = []
            for seed in seeds:
                tr_s, dv_s, np_cnt = train_asym_pair(arm, xv_tr, xa_tr, y_tr_t, xv_dv, xa_dv, seed, device)
                tr_m, _ = b1t.speaker_macro_metrics(y_tr_np, tr_s, fit_sup["spk"])
                dv_m, dv_ps = b1t.speaker_macro_metrics(y_dv_np, dv_s, dev_sup["spk"])
                srows.append({"seed": seed, "train_macro": tr_m, "dev_macro": dv_m, "dev_per_speaker": dv_ps, "train_dev_auroc_gap": tr_m["auroc"] - dv_m["auroc"]})
                saved_logits[f"{prefix}__{arm}__{target}__seed{seed}__dv"] = dv_s
            out["param_counts"][arm] = np_cnt
            out["primary"][target][arm] = {
                "dev_auroc": float(np.mean([r["dev_macro"]["auroc"] for r in srows])),
                "dev_auroc_sd": float(np.std([r["dev_macro"]["auroc"] for r in srows])),
                "dev_acc": float(np.mean([r["dev_macro"]["acc"] for r in srows])),
                "dev_nll": float(np.mean([r["dev_macro"]["nll"] for r in srows])),
                "dev_u": float(np.mean([r["dev_macro"]["u"] for r in srows])),
                "train_auroc": float(np.mean([r["train_macro"]["auroc"] for r in srows])),
                "train_dev_auroc_gap": float(np.mean([r["train_dev_auroc_gap"] for r in srows])),
                "per_speaker_dev_auroc": {
                    sp: float(np.mean([r["dev_per_speaker"][sp]["auroc"] for r in srows]))
                    for sp in sorted(set(str(x) for x in dev_sup["spk"]), key=lambda x: int(x[1:]))
                },
                "per_speaker_dev_u": {
                    sp: float(np.mean([r["dev_per_speaker"][sp]["u"] for r in srows]))
                    for sp in sorted(set(str(x) for x in dev_sup["spk"]), key=lambda x: int(x[1:]))
                },
                "per_seed_dev_auroc": [float(r["dev_macro"]["auroc"]) for r in srows],
            }
        f2 = out["primary"][target]["FUSE2"]
        a2 = out["primary"][target]["ADD2"]
        da = f2["dev_auroc"] - a2["dev_auroc"]
        out["primary"][target]["FUSE2_minus_ADD2"] = {"dev_auroc": da, "dev_u": f2["dev_u"] - a2["dev_u"]}
        out["gates"][target] = {
            "fuse2_auroc_ge_080": f2["dev_auroc"] >= 0.80,
            "fuse2_minus_add2_ge_010": da >= 0.10,
            "fuse2_u_gt_0": f2["dev_u"] > 0.0,
            "primary_pass": (f2["dev_auroc"] >= 0.80) and (da >= 0.10) and (f2["dev_u"] > 0.0),
        }

    # Word classifiers & privileged posterior matching
    for use_mlp, tag in ((False, "linear"), (True, "mlp")):
        out["word_classifiers"][tag] = {}
        out["posterior_matching"][tag] = {}
        for target, ya_tr_w, ya_dv_w, name in (("cmd_mismatch", ya_cmd_tr, ya_cmd_dv, "cmd"), ("col_mismatch", ya_col_tr, ya_col_dv, "col")):
            wc = {"audio": [], "video": []}
            pm_rows = []
            for seed in seeds:
                pa_tr, pa_dv = b1t.train_word_classifier(xa_rec_tr, ya_tr_w, xa_rec_dv, seed, device, use_mlp=use_mlp)
                pv_tr, pv_dv = b1t.train_word_classifier(xv_rec_tr, ya_tr_w, xv_rec_dv, seed, device, use_mlp=use_mlp)
                wc["audio"].append(float(np.mean(pa_dv.argmax(1) == ya_dv_w)))
                wc["video"].append(float(np.mean(pv_dv.argmax(1) == ya_dv_w)))
                pm_dv = np.clip(1.0 - np.sum(pa_dv[da_pos] * pv_dv[dv_pos], axis=1), 1e-12, 1.0 - 1e-12)
                dv_s = np.log(pm_dv / (1.0 - pm_dv))
                dv_m, _ = b1t.speaker_macro_metrics(dev_sup[target], dv_s, dev_sup["spk"])
                pm_rows.append(dv_m)
                saved_logits[f"{prefix}_pm_{tag}__{target}__seed{seed}__dv"] = dv_s
            out["word_classifiers"][tag][name] = {"audio_dev_acc": float(np.mean(wc["audio"])), "video_dev_acc": float(np.mean(wc["video"]))}
            out["posterior_matching"][tag][target] = {
                "dev_auroc": float(np.mean([r["auroc"] for r in pm_rows])),
                "dev_acc": float(np.mean([r["acc"] for r in pm_rows])),
                "dev_u": float(np.mean([r["u"] for r in pm_rows])),
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    os.makedirs(RUNS_B2, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    v2 = json.load(open(V2_PATH))
    cb0 = np.load(CORR_B0_PATH, allow_pickle=False)
    lb2 = np.load(LAYERS_B2_PATH, allow_pickle=False)
    cmeta = json.load(open(CORR_META_PATH))
    b1_rcpt = json.load(open(B1_RCPT_PATH))

    roles_arr = cb0["roles"]
    spks_arr = cb0["spks"]
    codes_arr = cb0["codes"]
    fit_mask = np.array([str(r) == "fit" for r in roles_arr])
    dev_mask = ~fit_mask
    fit_spks_rec = spks_arr[fit_mask]
    feat_idx = {(str(s), str(c)): i for i, (s, c) in enumerate(zip(spks_arr, codes_arr))}
    rec_meta_map = {(m["spk"], m["code"]): m for m in cmeta}
    raw_media = {(r["spk"], r["code"]): r for r in v2["pilot_recordings"].values()}

    y_cmd_all = np.array([CMDS.index(raw_media[(str(s), str(c))]["cmd"]) for s, c in zip(spks_arr, codes_arr)], dtype=np.int64)
    y_col_all = np.array([COLS.index(raw_media[(str(s), str(c))]["col"]) for s, c in zip(spks_arr, codes_arr)], dtype=np.int64)

    fit_sup = b1t.build_ordered_supports(v2["fit_blocks"], raw_media, rec_meta_map, feat_idx)
    dev_sup = b1t.build_ordered_supports(v2["dev_blocks"], raw_media, rec_meta_map, feat_idx)
    assert len(fit_sup["spk"]) == 1920 and len(dev_sup["spk"]) == 576

    # Step 3: 6-fit-speaker LOSO CV grid (ZERO dev access!)
    cv_table = []
    for ln in LAYERS:
        for pm in POOLINGS:
            X_fit = lb2[f"{ln}_{pm}"][fit_mask]
            for alpha in ALPHAS:
                cmd_acc = loso_ridge_acc(X_fit, y_cmd_all[fit_mask], fit_spks_rec, alpha)
                col_acc = loso_ridge_acc(X_fit, y_col_all[fit_mask], fit_spks_rec, alpha)
                comb = 0.5 * (cmd_acc + col_acc)
                cv_table.append({
                    "layer": ln,
                    "pooling": pm,
                    "dim": POOL_DIM[pm],
                    "alpha": alpha,
                    "loso_cmd_acc": cmd_acc,
                    "loso_col_acc": col_acc,
                    "loso_mean_acc": comb,
                    "loso_min_acc": min(cmd_acc, col_acc),
                })

    # Frozen deterministic tie-break:
    # 1. higher mean, 2. higher min, 3. smaller dim, 4. larger alpha, 5. LAYER_PREF order
    def sort_key(row: dict):
        return (
            round(row["loso_mean_acc"], 12),
            round(row["loso_min_acc"], 12),
            -row["dim"],
            row["alpha"],
            -LAYER_PREF.index(row["layer"]),
        )

    best = max(cv_table, key=sort_key)
    sel_key = f"{best['layer']}_{best['pooling']}"
    print(f"FIT-ONLY LOSO SELECTED: {sel_key} alpha={best['alpha']} (cmd={best['loso_cmd_acc']:.4f}, col={best['loso_col_acc']:.4f}, mean={best['loso_mean_acc']:.4f})", flush=True)

    # Step 4: Privileged diagnostics (NOT used for selection!)
    word_rf_diag = {}
    within_vs_loso = {}
    for ln in LAYERS:
        # Word-boundary RF pooling at selected alpha (diagnostic only!)
        wc_acc = loso_ridge_acc(lb2[f"{ln}_cmd_word"][fit_mask], y_cmd_all[fit_mask], fit_spks_rec, best["alpha"])
        wk_acc = loso_ridge_acc(lb2[f"{ln}_col_word"][fit_mask], y_col_all[fit_mask], fit_spks_rec, best["alpha"])
        # Dev accuracy of fit-trained word-boundary Ridge
        wc_dev = float(np.mean(ridge_predict(lb2[f"{ln}_cmd_word"][fit_mask], y_cmd_all[fit_mask], lb2[f"{ln}_cmd_word"][dev_mask], best["alpha"]) == y_cmd_all[dev_mask]))
        wk_dev = float(np.mean(ridge_predict(lb2[f"{ln}_col_word"][fit_mask], y_col_all[fit_mask], lb2[f"{ln}_col_word"][dev_mask], best["alpha"]) == y_col_all[dev_mask]))
        word_rf_diag[ln] = {"loso_cmd_acc": wc_acc, "loso_col_acc": wk_acc, "dev_cmd_acc": wc_dev, "dev_col_acc": wk_dev}

        X_sel_p = lb2[f"{ln}_{best['pooling']}"][fit_mask]
        within_vs_loso[ln] = {
            "within_5fold_cmd_acc": within_speaker_5fold_ridge_acc(X_sel_p, y_cmd_all[fit_mask], fit_spks_rec, best["alpha"]),
            "within_5fold_col_acc": within_speaker_5fold_ridge_acc(X_sel_p, y_col_all[fit_mask], fit_spks_rec, best["alpha"]),
            "loso_cmd_acc": loso_ridge_acc(X_sel_p, y_cmd_all[fit_mask], fit_spks_rec, best["alpha"]),
            "loso_col_acc": loso_ridge_acc(X_sel_p, y_col_all[fit_mask], fit_spks_rec, best["alpha"]),
        }

    seeds = [42] if args.replay else SEEDS
    saved_logits = {}

    # Step 1b: Corrected B1 baseline (sp-fixed audio_mean + video_mean)
    corr_b1_res = run_suite(
        cb0["audio_mean"].astype(np.float32),
        cb0["video_mean"].astype(np.float32),
        fit_mask, fit_sup, dev_sup, raw_media, spks_arr, codes_arr, device, seeds, "corr_b1", saved_logits,
    )
    # Exact delta vs historical B1
    b1_deltas = {}
    for t in TARGETS:
        b1_deltas[t] = {
            arm: {
                "auroc_delta": corr_b1_res["primary"][t][arm]["dev_auroc"] - b1_rcpt["summary"]["primary_agg"][t][arm]["dev_auroc"],
                "u_delta": corr_b1_res["primary"][t][arm]["dev_u"] - b1_rcpt["summary"]["primary_agg"][t][arm]["dev_u"],
            }
            for arm in ("AUDIO_ONLY", "VIDEO_ONLY", "ADD2", "FUSE2")
        }

    # Step 5: B2 selected audio + unchanged (sp-corrected) B1 video
    b2_res = run_suite(
        lb2[sel_key].astype(np.float32),
        cb0["video_mean"].astype(np.float32),
        fit_mask, fit_sup, dev_sup, raw_media, spks_arr, codes_arr, device, seeds, "b2_sel", saved_logits,
    )

    # Timing & nuisance probes on corrected metadata (strictly no cmd/col/filename!)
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
        full = np.load(os.path.join(RUNS_B2, "all_logits_b2_private.npz"), allow_pickle=False)
        max_d = max(float(np.max(np.abs(full[k] - arr))) for k, arr in saved_logits.items())
        out = {"replay_n_arrays": len(saved_logits), "max_abs_diff": max_d}
        json.dump(out, open(os.path.join(R, "A3_11B2_TRAIN_REPLAY_RECEIPT.json"), "w"), indent=2)
        print(f"B2 TRAIN REPLAY max_abs_diff={max_d:.3e} over {len(saved_logits)} arrays")
        return

    logits_path = os.path.join(RUNS_B2, "all_logits_b2_private.npz")
    np.savez_compressed(
        logits_path,
        dev_spk=dev_sup["spk"],
        dev_cmd_mismatch=dev_sup["cmd_mismatch"],
        dev_col_mismatch=dev_sup["col_mismatch"],
        **saved_logits,
    )
    receipt = {
        "schema_version": "paper_a_a3_11b2_train_receipt_v1",
        "status": "A3_11B2_TRAIN_COMPLETE",
        "date": "2026-12-29",
        "device": str(device),
        "elapsed_s": round(time.time() - t0, 2),
        "peak_gpu_mib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if torch.cuda.is_available() else 0.0,
        "protocol_sha256": sha256_file(PROTO_PATH),
        "private_logits_sha256": sha256_file(logits_path),
        "selected_audio_config": best,
        "loso_cv_table_75": cv_table,
        "privileged_word_boundary_rf_diag": word_rf_diag,
        "privileged_within_vs_loso_diag": within_vs_loso,
        "corrected_b1_baseline": corr_b1_res,
        "corrected_b1_deltas_vs_b1": b1_deltas,
        "b2_selected_models": b2_res,
        "timing_and_nuisance_controls": controls,
    }
    out_rcpt = os.path.join(R, "A3_11B2_TRAIN_RECEIPT.json")
    with open(out_rcpt, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"Wrote {out_rcpt} (elapsed={receipt['elapsed_s']}s)")
    for t in TARGETS:
        f2 = b2_res["primary"][t]["FUSE2"]
        a2 = b2_res["primary"][t]["ADD2"]
        g = b2_res["gates"][t]
        print(f"  [B2 {t}] FUSE2 AUROC={f2['dev_auroc']:.4f} U={f2['dev_u']:+.4f} | ADD2={a2['dev_auroc']:.4f} | d={f2['dev_auroc']-a2['dev_auroc']:+.4f} | PASS={g['primary_pass']}")


if __name__ == "__main__":
    main()
