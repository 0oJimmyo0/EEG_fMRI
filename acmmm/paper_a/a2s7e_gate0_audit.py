"""A2-S7E Gate 0: Corrective fidelity audit before any new strict-budget experiments.

Addresses all four mandatory Gate 0 items:
  1. Audits S7D-R RES diagnostic outer-train vs inner-val source overlap & PCA basis
     mismatch; re-runs corrected source-disjoint, coordinate-consistent RES init
     sensitivity (zero vs rand_1e-2 vs rand_5e-2) distinguishing exact vs near-equality.
  2. Audits S7D attribute-probe CV PCA nesting; re-runs d32 attribute probes with
     PCA fit strictly inside each source-combo-disjoint fold (no full-train PCA leak).
  3. Independently replays representative historical S7D neural HP selection & training
     using independently written PyTorch code (zero import of a2s7d_models/a2s7d_task3_train).
  4. Explicitly reconstructs historical 3-way positive classification:
     U = NLL(ADD) - NLL(f), L_D1 = NLL(D1) - NLL(f), V = NLL(PREV) - NLL(f),
     including adjusted lower bounds exceeding 0.005 nats.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import logsumexp, softmax
from scipy.stats import t as tdist
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import torch
from torch import nn

from acmmm.paper_a import a2s7e_common as c


# ---------------------------------------------------------------------------
# Independent minimal PyTorch model definitions (zero import from a2s7d_*)
# ---------------------------------------------------------------------------

class _IndEnc(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(),
            nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _IndConcat(nn.Module):
    def __init__(self, d: int, h: int, hf: int, K: int = 2):
        super().__init__()
        self.enc1 = _IndEnc(d, h)
        self.enc2 = _IndEnc(d, h)
        self.fuse = nn.Sequential(
            nn.Linear(2 * h, hf), nn.GELU(),
            nn.Linear(hf, hf), nn.GELU(),
            nn.Linear(hf, K),
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([self.enc1(x1), self.enc2(x2)], dim=1))


class _IndRES(nn.Module):
    def __init__(self, d: int, h: int, hr: int, K: int = 2):
        super().__init__()
        self.enc1 = _IndEnc(d, h)
        self.enc2 = _IndEnc(d, h)
        self.head1 = nn.Linear(h, K)
        self.head2 = nn.Linear(h, K)
        self.residual = nn.Sequential(
            nn.Linear(2 * h, hr), nn.GELU(),
            nn.Linear(hr, hr), nn.GELU(),
            nn.Linear(hr, K),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        h1, h2 = self.enc1(x1), self.enc2(x2)
        return self.head1(h1) + self.head2(h2) + self.residual(torch.cat([h1, h2], dim=1))


def _a2s4_code(*parts: int) -> int:
    return int(np.random.SeedSequence([0xA2, 0x54] + [int(p) for p in parts]).generate_state(1)[0])


def _a2s7d_code(*parts: int) -> int:
    return int(np.random.SeedSequence([0xA2, 0x57, 0xD0] + [int(p) for p in parts]).generate_state(1)[0])


def _allowed(shape: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    if rows is not None:
        a = shape[rows]
        loc = np.argwhere(a[:, None] == a[None, :])
        return rows[loc].astype(np.int64)
    return np.argwhere(shape[:, None] == shape[None, :]).astype(np.int64)


def _hist_folds(shape: np.ndarray, tex: np.ndarray, col: np.ndarray, seed: int) -> np.ndarray:
    combos = list(zip(shape.tolist(), tex.tolist(), col.tolist()))
    uniq = sorted(set(combos))
    rng = np.random.default_rng(int(seed) * 1009 + 17)
    mp = {}
    for sh in range(10):
        sc = [u for u in uniq if u[0] == sh]
        p = rng.permutation(len(sc))
        for pos, pi in enumerate(p):
            mp[sc[int(pi)]] = int(pos % 3)
    return np.array([mp[u] for u in combos], dtype=np.int64)


def _hist_nested_pool(allowed: np.ndarray, hist_n: int, max_n: int,
                      h_parts: tuple[int, ...], e_parts: tuple[int, ...], seed: int) -> np.ndarray:
    n_a = int(allowed.shape[0])
    rh = np.random.default_rng(_a2s4_code(seed, 7100, *h_parts))
    ih = rh.choice(n_a, size=hist_n, replace=False).astype(np.int64)
    if max_n <= hist_n:
        return allowed[ih[:max_n]]
    used = np.zeros(n_a, dtype=bool)
    used[ih] = True
    rem = np.flatnonzero(~used)
    re = np.random.default_rng(_a2s7d_code(seed, 9200, *e_parts))
    ie = re.choice(rem, size=max_n - hist_n, replace=False).astype(np.int64)
    return allowed[np.concatenate([ih, ie])]


def _nll(eta: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(logsumexp(eta, axis=1) - eta[np.arange(y.size), y]))


# ---------------------------------------------------------------------------
# Gate 0.1: Corrected RES diagnostic (source-disjoint, coordinate-consistent)
# ---------------------------------------------------------------------------

def audit_res_diagnostic(device: torch.device) -> dict[str, Any]:
    rows = []
    # Quantify historical S7D-R source overlap first
    overlap_audit = []
    for seed in (42, 1042):
        z = np.load(c.SOURCE_A2S4_STAGE / f"features/seed{seed}/resnet18_imagenet1k_v1_pooled_features.npz", allow_pickle=False)
        sh, tx, co = z["train_shape"].astype(np.int64), z["train_texture"].astype(np.int64), z["train_color"].astype(np.int64)
        feats = z["train_features"].astype(np.float64)
        te_feats = z["test_features"].astype(np.float64)
        perm = np.random.default_rng(seed).permutation(10)
        folds = _hist_folds(sh, tx, co, seed)
        all_tr = _allowed(sh)
        p_out = _hist_nested_pool(all_tr, 1024, 4096, (1,), (1,), seed)
        tr_r = np.where(folds != 0)[0]
        va_r = np.where(folds == 0)[0]
        p_tr_f0 = _hist_nested_pool(_allowed(sh, tr_r), 1024, 4096, (2, 0), (2, 0), seed)
        p_va_a = _allowed(sh, va_r)
        p_va_f0 = p_va_a[np.random.default_rng(_a2s4_code(seed, 7100, 3, 0)).choice(p_va_a.shape[0], size=1024, replace=False)]

        # Historical S7D-R defect: outer train images overlapped with fold-0 val images!
        ov_imgs = len(set(p_out.ravel().tolist()) & set(p_va_f0.ravel().tolist()))
        overlap_audit.append({"seed": seed, "hist_s7dr_outer_train_vs_fold0_val_image_overlap": ov_imgs})

        # Corrected: strictly use fold-0 train pairs AND fold-0 inner PCA for BOTH train & val!
        pca1 = PCA(n_components=32, svd_solver="full").fit(feats[np.unique(p_tr_f0[:, 0])])
        pca2 = PCA(n_components=32, svd_solver="full").fit(feats[np.unique(p_tr_f0[:, 1])])
        X1_tr = pca1.transform(feats[p_tr_f0[:, 0]])
        X2_tr = pca2.transform(feats[p_tr_f0[:, 1]])
        X1_va = pca1.transform(feats[p_va_f0[:, 0]])
        X2_va = pca2.transform(feats[p_va_f0[:, 1]])
        y_tr = (co[p_tr_f0[:, 1]] == perm[tx[p_tr_f0[:, 0]]]).astype(np.int64)
        y_va = (co[p_va_f0[:, 1]] == perm[tx[p_va_f0[:, 0]]]).astype(np.int64)
        # Verify zero overlap
        assert len(set(p_tr_f0.ravel().tolist()) & set(p_va_f0.ravel().tolist())) == 0
        # Eval on official test images transformed with same fold-0 PCA
        ev_p = _allowed(z["test_shape"].astype(np.int64))
        X1_ev = pca1.transform(te_feats[ev_p[:, 0]])
        X2_ev = pca2.transform(te_feats[ev_p[:, 1]])
        y_ev = (z["test_color"][ev_p[:, 1]] == perm[z["test_texture"][ev_p[:, 0]]]).astype(np.int64)

        for init_mode, std in (("zero", 0.0), ("rand_1e-2", 1e-2), ("rand_5e-2", 5e-2)):
            torch.manual_seed(42)
            m = _IndRES(32, 64, 128, 2).to(device)
            if std > 0.0:
                torch.manual_seed(9999)
                nn.init.normal_(m.residual[-1].weight, mean=0.0, std=std)
                nn.init.zeros_(m.residual[-1].bias)
            init_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
            tx1 = torch.as_tensor(X1_tr, dtype=torch.float32, device=device)
            tx2 = torch.as_tensor(X2_tr, dtype=torch.float32, device=device)
            ty = torch.as_tensor(y_tr, dtype=torch.int64, device=device)
            vx1 = torch.as_tensor(X1_va, dtype=torch.float32, device=device)
            vx2 = torch.as_tensor(X2_va, dtype=torch.float32, device=device)
            vy = torch.as_tensor(y_va, dtype=torch.int64, device=device)
            m.train(); opt.zero_grad()
            nn.CrossEntropyLoss()(m(tx1[:256], tx2[:256]), ty[:256]).backward()
            g_r0 = float(m.residual[0].weight.grad.norm().item())
            g_rl = float(m.residual[-1].weight.grad.norm().item())
            g_ah = float(m.head1.weight.grad.norm().item())
            best_v = float("inf"); best_ep = 0; best_st = None
            rng_b = torch.Generator(device="cpu").manual_seed(777)
            for ep in range(1, 61):
                m.train()
                pm = torch.randperm(tx1.shape[0], generator=rng_b)
                for s in range(0, tx1.shape[0], 256):
                    idx = pm[s:s+256].to(device)
                    opt.zero_grad(set_to_none=True)
                    nn.CrossEntropyLoss()(m(tx1[idx], tx2[idx]), ty[idx]).backward()
                    opt.step()
                m.eval()
                with torch.no_grad():
                    vn = float(nn.CrossEntropyLoss()(m(vx1, vx2), vy).item())
                if vn < best_v - 1e-12:
                    best_v = vn; best_ep = ep
                    best_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            m.load_state_dict(best_st); m.eval()
            with torch.no_grad():
                ex1 = torch.as_tensor(X1_ev, dtype=torch.float32, device=device)
                ex2 = torch.as_tensor(X2_ev, dtype=torch.float32, device=device)
                eta = m(ex1, ex2).cpu().numpy().astype(np.float64)
                p1 = softmax(eta, axis=1)[:, 1]
            res_move = float(math.sqrt(sum(
                float(torch.sum((best_st[k] - init_st[k]) ** 2).item())
                for k in best_st if k.startswith("residual.")
            )))
            rows.append({
                "seed": seed, "init_mode": init_mode,
                "step1_grad_res_first": g_r0, "step1_grad_res_last": g_rl,
                "step1_grad_add_head1": g_ah, "best_epoch": best_ep,
                "best_val_nll": best_v, "residual_param_move_l2": res_move,
                "eval_nll": _nll(eta, y_ev), "eval_auroc": float(roc_auc_score(y_ev, p1)),
            })
    return {"historical_overlap_audit": overlap_audit, "corrected_runs": rows}


# ---------------------------------------------------------------------------
# Gate 0.2: Nested PCA attribute-probe CV audit
# ---------------------------------------------------------------------------

def audit_nested_attribute_probes() -> dict[str, Any]:
    diffs_tex = []
    diffs_col = []
    per_seed = []
    for seed in (42, 1042, 2042):
        z = np.load(c.SOURCE_A2S4_STAGE / f"features/seed{seed}/resnet18_imagenet1k_v1_pooled_features.npz", allow_pickle=False)
        feats = z["train_features"].astype(np.float64)
        te_feats = z["test_features"].astype(np.float64)
        sh, tx, co = z["train_shape"].astype(np.int64), z["train_texture"].astype(np.int64), z["train_color"].astype(np.int64)
        folds = _hist_folds(sh, tx, co, seed)
        t2_hist = c.read_json(c.HIST_A2S7D_STAGE / f"task2_v1/seed{seed}.json")["probe_summary"]["d32"]

        def run_nested(y_tr_all, y_te_all):
            best_c, best_ll = None, float("inf")
            for C in (0.001, 0.01, 0.1, 1.0, 10.0):
                lls = []
                for f in range(3):
                    tr = folds != f; va = folds == f
                    pca = PCA(n_components=32, svd_solver="full").fit(feats[tr])
                    Xtr = pca.transform(feats[tr]); Xva = pca.transform(feats[va])
                    mu = Xtr.mean(0); sd = np.where(Xtr.std(0) < 1e-8, 1.0, Xtr.std(0))
                    clf = LogisticRegression(C=C, solver="lbfgs", max_iter=300, tol=1e-4)
                    clf.fit((Xtr - mu) / sd, y_tr_all[tr])
                    P = clf.predict_proba((Xva - mu) / sd)
                    yv = y_tr_all[va]
                    lls.append(float(-np.mean(np.log(np.clip(P[np.arange(yv.size), yv], 1e-12, 1.0)))))
                if np.mean(lls) < best_ll:
                    best_ll = float(np.mean(lls)); best_c = C
            pca_o = PCA(n_components=32, svd_solver="full").fit(feats)
            Xtr = pca_o.transform(feats); Xte = pca_o.transform(te_feats)
            mu = Xtr.mean(0); sd = np.where(Xtr.std(0) < 1e-8, 1.0, Xtr.std(0))
            clf = LogisticRegression(C=best_c, solver="lbfgs", max_iter=400, tol=1e-4)
            clf.fit((Xtr - mu) / sd, y_tr_all)
            pred = np.argmax(clf.predict_proba((Xte - mu) / sd), axis=1)
            bacc = float(np.mean([np.mean(pred[y_te_all == k] == k) for k in range(10)]))
            return best_c, bacc

        ct, bt = run_nested(tx, z["test_texture"].astype(np.int64))
        cc, bc = run_nested(co, z["test_color"].astype(np.int64))
        dt = bt - float(t2_hist["texture_test_bacc"])
        dc = bc - float(t2_hist["color_test_bacc"])
        diffs_tex.append(dt); diffs_col.append(dc)
        per_seed.append({
            "seed": seed,
            "tex_nested_C": ct, "tex_nested_bacc": bt, "tex_hist_bacc": t2_hist["texture_test_bacc"], "tex_diff": dt,
            "col_nested_C": cc, "col_nested_bacc": bc, "col_hist_bacc": t2_hist["color_test_bacc"], "col_diff": dc,
        })
    return {
        "n_seeds": len(per_seed),
        "max_abs_tex_bacc_diff": float(max(abs(x) for x in diffs_tex)),
        "max_abs_col_bacc_diff": float(max(abs(x) for x in diffs_col)),
        "per_seed": per_seed,
    }


# ---------------------------------------------------------------------------
# Gate 0.3: Independent neural HP selection & training replay
# ---------------------------------------------------------------------------

def independent_selection_replay(device: torch.device) -> dict[str, Any]:
    """Independently replay historical S7D seed 42 d32 n=256 natural CONCAT selection."""
    seed = 42
    z = np.load(c.SOURCE_A2S4_STAGE / f"features/seed{seed}/resnet18_imagenet1k_v1_pooled_features.npz", allow_pickle=False)
    feats = z["train_features"].astype(np.float64)
    sh, tx, co = z["train_shape"].astype(np.int64), z["train_texture"].astype(np.int64), z["train_color"].astype(np.int64)
    perm = np.random.default_rng(seed).permutation(10)
    folds = _hist_folds(sh, tx, co, seed)
    inner = []
    for f in range(3):
        tr_r = np.where(folds != f)[0]; va_r = np.where(folds == f)[0]
        p_tr = _hist_nested_pool(_allowed(sh, tr_r), 1024, 4096, (2, f), (2, f), seed)[:256]
        p_va_a = _allowed(sh, va_r)
        p_va = p_va_a[np.random.default_rng(_a2s4_code(seed, 7100, 3, f)).choice(p_va_a.shape[0], size=1024, replace=False)]
        pca1 = PCA(n_components=32, svd_solver="full").fit(feats[np.unique(p_tr[:, 0])])
        pca2 = PCA(n_components=32, svd_solver="full").fit(feats[np.unique(p_tr[:, 1])])
        inner.append((
            pca1.transform(feats[p_tr[:, 0]]), pca2.transform(feats[p_tr[:, 1]]),
            (co[p_tr[:, 1]] == perm[tx[p_tr[:, 0]]]).astype(np.int64),
            pca1.transform(feats[p_va[:, 0]]), pca2.transform(feats[p_va[:, 1]]),
            (co[p_va[:, 1]] == perm[tx[p_va[:, 0]]]).astype(np.int64),
        ))
    hp_grid = [(3e-3, 1e-4), (3e-3, 1e-2), (1e-3, 1e-4), (1e-3, 1e-2)]
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    best_v, best_hp, best_eps = float("inf"), None, None
    ind_grid = []
    for lr, wd in hp_grid:
        fvals, feps = [], []
        for (X1, X2, y, V1, V2, vy) in inner:
            torch.manual_seed(42)
            m = _IndConcat(32, 64, 128, 2).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
            tx1 = torch.as_tensor(X1, dtype=torch.float32, device=device)
            tx2 = torch.as_tensor(X2, dtype=torch.float32, device=device)
            ty = torch.as_tensor(y, dtype=torch.int64, device=device)
            vx1 = torch.as_tensor(V1, dtype=torch.float32, device=device)
            vx2 = torch.as_tensor(V2, dtype=torch.float32, device=device)
            vyt = torch.as_tensor(vy, dtype=torch.int64, device=device)
            rng_b = torch.Generator(device="cpu").manual_seed(42 + 777)
            bv, be, bst = float("inf"), 0, None
            for ep in range(1, 201):
                m.train()
                pm = torch.randperm(256, generator=rng_b)
                opt.zero_grad(set_to_none=True)
                nn.CrossEntropyLoss()(m(tx1[pm.to(device)], tx2[pm.to(device)]), ty[pm.to(device)]).backward()
                opt.step()
                m.eval()
                with torch.no_grad():
                    vn = float(nn.CrossEntropyLoss()(m(vx1, vx2), vyt).item())
                if vn < bv - 1e-12:
                    bv, be = vn, ep
                if ep - be >= 30:
                    break
            fvals.append(bv); feps.append(be)
        mv = float(np.mean(fvals))
        ind_grid.append({"lr": lr, "wd": wd, "mean_val_nll": mv, "fold_epochs": feps})
        if mv < best_v - 1e-12:
            best_v, best_hp, best_eps = mv, (lr, wd), feps
    sel_ep = max(1, int(round(float(np.mean(best_eps)))))
    hist = c.read_json(c.HIST_A2S7D_STAGE / "task3_v1/d32_n256_natural/seed42.json")["archs"]["CONCAT"]
    return {
        "case": "seed42_d32_n256_natural_CONCAT",
        "ind_selected_hp": list(best_hp),
        "hist_selected_hp": [hist["selected_lr"], hist["selected_wd"]],
        "ind_selected_epochs": sel_ep,
        "hist_selected_epochs": hist["selected_epochs"],
        "ind_mean_val_nll": best_v,
        "hist_mean_val_nll": hist["mean_inner_val_nll"],
        "val_nll_abs_diff": abs(best_v - hist["mean_inner_val_nll"]),
        "hp_match": list(best_hp) == [hist["selected_lr"], hist["selected_wd"]],
        "epoch_match": sel_ep == hist["selected_epochs"],
    }


# ---------------------------------------------------------------------------
# Gate 0.4: Explicit 3-way historical classification reconstruction
# ---------------------------------------------------------------------------

def reconstruct_three_way_classification() -> dict[str, Any]:
    t1 = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7DR_TASK1_INFERENCE_AUDIT_RECEIPT.json")
    t3_root = c.HIST_A2S7D_STAGE / "task3_v1"
    rows = []
    n_three_way_margin = 0
    for space in ("d32", "raw"):
        for budget in (256, 1024, 4096):
            for regime in ("natural", "balanced_prior_corrected"):
                prev_nlls = []
                for seed in c.COMM_SEEDS:
                    t2 = c.read_json(c.HIST_A2S7D_STAGE / f"task2_v1/seed{seed}.json")
                    pr = [r for r in t2["records"] if r["model"] == "PREV" and r["space"] == space and r["budget"] == budget][0]
                    prev_nlls.append(float(pr["metrics"]["nll"]))
                prev_arr = np.array(prev_nlls, dtype=np.float64)
                add_nlls = np.array([
                    float(np.mean([r["metrics_full"]["nll"] for r in c.read_json(t3_root / f"{space}_n{budget}_{regime}/seed{s}.json")["archs"]["ADD"]["inits"]]))
                    for s in c.COMM_SEEDS
                ])
                for arch in ("CONCAT", "RES", "LRTF", "MIF"):
                    f_nlls, l1_arr = [], []
                    for s in c.COMM_SEEDS:
                        sd = c.read_json(t3_root / f"{space}_n{budget}_{regime}/seed{s}.json")["archs"][arch]["inits"]
                        f_nlls.append(float(np.mean([r["metrics_full"]["nll"] for r in sd])))
                        l1_arr.append(float(np.mean([r["L_D1"] for r in sd])))
                    f_arr = np.array(f_nlls, dtype=np.float64)
                    l1 = np.array(l1_arr, dtype=np.float64)

                    def lb(vec, M):
                        m = float(vec.mean())
                        se = float(vec.std(ddof=1) / math.sqrt(vec.size))
                        ta = float(tdist.ppf(1.0 - 0.05 / (2.0 * M), vec.size - 1))
                        return m, m - ta * se, m + ta * se

                    u_m, u_lo, u_hi = lb(add_nlls - f_arr, 48)
                    v_m, v_lo, v_hi = lb(prev_arr - f_arr, 48)
                    l_m, l_lo, l_hi = lb(l1, 192)
                    three_way = bool(u_lo > 0.005 and v_lo > 0.005 and l_lo > 0.005)
                    if three_way:
                        n_three_way_margin += 1
                    if three_way or (u_lo > 0 and v_lo > 0 and l_lo > 0):
                        rows.append({
                            "space": space, "budget": budget, "regime": regime, "arch": arch,
                            "U_M48": {"mean": u_m, "ci_lo": u_lo, "ci_hi": u_hi},
                            "V_M48": {"mean": v_m, "ci_lo": v_lo, "ci_hi": v_hi},
                            "L_D1_M192": {"mean": l_m, "ci_lo": l_lo, "ci_hi": l_hi},
                            "three_way_ci_lo_gt_0005": three_way,
                        })
    return {"total_cells": 48, "n_three_way_ci_lo_gt_0005": n_three_way_margin, "supported_cells": rows}


def main() -> None:
    t0 = time.time()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cpu")
    torch.set_num_threads(2)

    # Verify historical preservation & official refs
    hist_ok = True
    for rel in c.PRESERVED_HISTORICAL_FILES:
        assert (c.WORKTREE / rel).is_file(), f"missing historical file {rel}"
    refs = {}
    for name, info in c.OFFICIAL_REFS.items():
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=info["path"], text=True).strip()
        assert head == info["commit"], f"ref mismatch {name}: {head}"
        refs[name] = head

    res_audit = audit_res_diagnostic(device)
    probe_audit = audit_nested_attribute_probes()
    sel_replay = independent_selection_replay(device)
    three_way = reconstruct_three_way_classification()

    receipt = {
        "schema_version": "paper_a_a2s7e_gate0_v1",
        "status": "A2S7E_GATE0_COMPLETE",
        "date": "2026-12-24",
        "starting_head": c.START_HEAD,
        "official_refs": refs,
        "res_diagnostic_correction": res_audit,
        "nested_attribute_probe_audit": probe_audit,
        "independent_selection_replay": sel_replay,
        "three_way_classification_reconstruction": three_way,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S7E_GATE0_AUDIT_RECEIPT.json", receipt)
    print(json.dumps({
        "status": receipt["status"],
        "hist_overlap": res_audit["historical_overlap_audit"],
        "probe_max_tex_diff": probe_audit["max_abs_tex_bacc_diff"],
        "probe_max_col_diff": probe_audit["max_abs_col_bacc_diff"],
        "sel_replay_hp_match": sel_replay["hp_match"],
        "sel_replay_epoch_match": sel_replay["epoch_match"],
        "sel_replay_val_diff": sel_replay["val_nll_abs_diff"],
        "three_way_ci_lo_gt_0005": three_way["n_three_way_ci_lo_gt_0005"],
        "elapsed_s": receipt["elapsed_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
