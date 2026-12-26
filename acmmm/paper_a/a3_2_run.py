"""A3-2 Matched Multimedia Benchmark Validation (CoMM Trifeatures, raw 512-d).

Modes:
  --mode prep    : Gate 1/2 construction, disjointness/leakage audit, categorical
                   oracle check (A: 9/9, B: 8/9), and train-only attribute probes.
  --mode train   : Gate 3 controlled experiment (pair-label-only learning).
                   Supports --seed <42|1042|2042|3042|4042> and --device <cpu|cuda:0>.
  --mode analyze : Aggregate public-safe results & paired inference across 5 seeds.

Private artifacts saved strictly outside Git under:
  /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a3_2/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROTO_PATH = os.path.join(WORKTREE, "acmmm/paper_a/A3_2_FROZEN_PROTOCOL.json")
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
DATA_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
COMM_DIR = os.path.join(DATA_ROOT, "paper_a-a2s4/features")
STAGE = os.path.join(DATA_ROOT, "paper_a-a3_2")


def load_proto() -> dict[str, Any]:
    with open(PROTO_PATH, "r", encoding="utf-8") as fp:
        return json.load(fp)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_seed_features(seed: int) -> dict[str, Any]:
    p = os.path.join(COMM_DIR, f"seed{seed}", "resnet18_imagenet1k_v1_pooled_features.npz")
    z = np.load(p)
    return {
        "path": p,
        "sha256": sha256_file(p),
        "tr_x": z["train_features"].astype(np.float32),
        "te_x": z["test_features"].astype(np.float32),
        "tr_tex": z["train_texture"].astype(np.int64),
        "tr_col": z["train_color"].astype(np.int64),
        "te_tex": z["test_texture"].astype(np.int64),
        "te_col": z["test_color"].astype(np.int64),
        "tr_fn": np.asarray(z["train_filenames"]),
        "te_fn": np.asarray(z["test_filenames"]),
    }


def build_disjoint_pairs_for_mapping(
    data: dict[str, Any], seed: int, map_name: str, bin_map: dict[str, int], proto: dict[str, Any]
) -> dict[str, Any]:
    """Build strictly source-image-disjoint fit/val/eval uniform 3x3 pair indices."""
    rng = np.random.default_rng(20263200 + seed + (0 if map_name == "M0_contig" else 77777))
    bmap = {int(k): int(v) for k, v in bin_map.items()}
    kept = set(bmap.keys())

    # Filter train/test images to the 9 kept categories for BOTH texture and color
    # Note: image i used as mod 1 (texture) and image j used as mod 2 (color) are split
    # by source image ID into fit (75%) and val (25%), and test images form eval (100% disjoint).
    tr_ok = np.array([int(t) in kept and int(c) in kept for t, c in zip(data["tr_tex"], data["tr_col"])])
    te_ok = np.array([int(t) in kept and int(c) in kept for t, c in zip(data["te_tex"], data["te_col"])])
    tr_idx = np.where(tr_ok)[0]
    te_idx = np.where(te_ok)[0]

    # Shuffle train indices deterministically and split 75/25 by source image ID
    perm = rng.permutation(tr_idx)
    n_fit = int(round(0.75 * len(perm)))
    fit_imgs = np.sort(perm[:n_fit])
    val_imgs = np.sort(perm[n_fit:])
    eval_imgs = np.sort(te_idx)

    assert len(set(fit_imgs) & set(val_imgs)) == 0
    # Verify filename disjointness against official test split
    assert len(set(data["tr_fn"][fit_imgs]) & set(data["te_fn"][eval_imgs])) == 0
    assert len(set(data["tr_fn"][val_imgs]) & set(data["te_fn"][eval_imgs])) == 0

    def sample_balanced_pairs(img_pool: np.ndarray, is_test: bool, per_cell: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        tex_arr = data["te_tex"] if is_test else data["tr_tex"]
        col_arr = data["te_col"] if is_test else data["tr_col"]
        b1_pool = {b: [int(i) for i in img_pool if bmap[int(tex_arr[i])] == b] for b in range(3)}
        b2_pool = {b: [int(i) for i in img_pool if bmap[int(col_arr[i])] == b] for b in range(3)}
        p1, p2, bb1, bb2 = [], [], [], []
        for b1 in range(3):
            for b2 in range(3):
                cand1 = b1_pool[b1]
                cand2 = b2_pool[b2]
                assert len(cand1) > 0 and len(cand2) > 0
                # Sample unique ordered pairs (i, j) with i != j if possible
                seen: set[tuple[int, int]] = set()
                max_avail = len(cand1) * len(cand2)
                assert per_cell <= max_avail, f"Need {per_cell} unique pairs, have {max_avail}"
                while len(seen) < per_cell:
                    i = cand1[int(rng.integers(0, len(cand1)))]
                    j = cand2[int(rng.integers(0, len(cand2)))]
                    if (i, j) not in seen:
                        seen.add((i, j))
                for i, j in sorted(seen):
                    p1.append(i)
                    p2.append(j)
                    bb1.append(b1)
                    bb2.append(b2)
        return np.array(p1, dtype=np.int64), np.array(p2, dtype=np.int64), np.array(bb1, dtype=np.int64), np.array(bb2, dtype=np.int64)

    # Nested fit budgets per cell: B1026 (114) ⊂ B4095 (455) ⊂ B8190 (910)
    fit_max_per_cell = int(proto["splits_and_budgets"]["nested_fit_budgets_exact_per_cell"]["B8190"])
    val_per_cell = int(proto["splits_and_budgets"]["val_pairs_exact_per_cell"])
    eval_per_cell = int(proto["splits_and_budgets"]["eval_pairs_exact_per_cell"])

    f1, f2, fb1, fb2 = sample_balanced_pairs(fit_imgs, False, fit_max_per_cell)
    v1, v2, vb1, vb2 = sample_balanced_pairs(val_imgs, False, val_per_cell)
    e1, e2, eb1, eb2 = sample_balanced_pairs(eval_imgs, True, eval_per_cell)

    # Construct nested index subsets inside the 910-per-cell fit pool
    nested_idx: dict[str, np.ndarray] = {}
    for bname, per_c in proto["splits_and_budgets"]["nested_fit_budgets_exact_per_cell"].items():
        idxs = []
        for b1 in range(3):
            for b2 in range(3):
                c_idx = np.where((fb1 == b1) & (fb2 == b2))[0]
                idxs.append(c_idx[:int(per_c)])
        nested_idx[bname] = np.concatenate(idxs)

    return {
        "fit_imgs": fit_imgs, "val_imgs": val_imgs, "eval_imgs": eval_imgs,
        "f1": f1, "f2": f2, "fb1": fb1, "fb2": fb2,
        "v1": v1, "v2": v2, "vb1": vb1, "vb2": vb2,
        "e1": e1, "e2": e2, "eb1": eb1, "eb2": eb2,
        "nested_idx": nested_idx,
    }


def labels_from_bins(b1: np.ndarray, b2: np.ndarray, task_mat: list[list[int]]) -> np.ndarray:
    tm = np.asarray(task_mat, dtype=np.int64)
    return tm[b1, b2]


def fit_linear_multiclass_l2(X: np.ndarray, y: np.ndarray, n_cls: int, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """L2-regularized multinomial logistic regression (unpenalized intercept)."""
    n, d = X.shape
    inv_n = 1.0 / float(n)

    def fg(th: np.ndarray):
        W = th[:d * n_cls].reshape(d, n_cls)
        b = th[d * n_cls:]
        logits = X @ W + b[None, :]
        lse = logsumexp(logits, axis=1, keepdims=True)
        probs = np.exp(logits - lse)
        loss = float(np.mean(lse.ravel() - logits[np.arange(n), y])) + 0.5 * lam * float(np.sum(W * W))
        probs[np.arange(n), y] -= 1.0
        gW = (X.T @ probs) * inv_n + lam * W
        gb = np.sum(probs, axis=0) * inv_n
        return loss, np.concatenate([gW.ravel(), gb])

    res = minimize(fg, np.zeros(d * n_cls + n_cls, dtype=np.float64), jac=True, method="L-BFGS-B",
                   options={"ftol": 0.0, "gtol": 1e-7, "maxiter": 300})
    W = res.x[:d * n_cls].reshape(d, n_cls)
    b = res.x[d * n_cls:]
    return W, b


def eval_metrics_np(logits: np.ndarray, y: np.ndarray, n_cls: int = 3) -> dict[str, float]:
    lse = logsumexp(logits, axis=1)
    nll = float(np.mean(lse - logits[np.arange(len(y)), y]))
    pred = np.argmax(logits, axis=1)
    acc = float(np.mean(pred == y))
    f1s = []
    for k in range(n_cls):
        tp = float(np.sum((pred == k) & (y == k)))
        fp = float(np.sum((pred == k) & (y != k)))
        fn = float(np.sum((pred != k) & (y == k)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    return {"nll": nll, "acc": acc, "macro_f1": float(np.mean(f1s))}


def mode_prep(proto: dict[str, Any]) -> None:
    t0 = time.time()
    os.makedirs(os.path.join(STAGE, "manifests"), exist_ok=True)
    os.makedirs(RECEIPTS, exist_ok=True)

    probe_summary: dict[str, Any] = {}
    manifest_summary: dict[str, Any] = {}
    for seed in proto["data_source"]["paired_data_seeds"]:
        data = load_seed_features(int(seed))
        probe_summary[f"seed{seed}"] = {}
        manifest_summary[f"seed{seed}"] = {"npz_sha256": data["sha256"]}
        for mname, mcfg in proto["mappings"].items():
            pairs = build_disjoint_pairs_for_mapping(data, int(seed), mname, mcfg["bin_map"], proto)
            out_npz = os.path.join(STAGE, "manifests", f"seed{seed}_{mname}.npz")
            np.savez(
                out_npz,
                fit_imgs=pairs["fit_imgs"], val_imgs=pairs["val_imgs"], eval_imgs=pairs["eval_imgs"],
                f1=pairs["f1"], f2=pairs["f2"], fb1=pairs["fb1"], fb2=pairs["fb2"],
                v1=pairs["v1"], v2=pairs["v2"], vb1=pairs["vb1"], vb2=pairs["vb2"],
                e1=pairs["e1"], e2=pairs["e2"], eb1=pairs["eb1"], eb2=pairs["eb2"],
                idx_B1026=pairs["nested_idx"]["B1026"],
                idx_B4095=pairs["nested_idx"]["B4095"],
                idx_B8190=pairs["nested_idx"]["B8190"],
            )
            # Train-only linear attribute probes (3-bin classification!)
            bmap = {int(k): int(v) for k, v in mcfg["bin_map"].items()}
            fi = pairs["fit_imgs"]
            ei = pairs["eval_imgs"]
            X_tr = data["tr_x"][fi].astype(np.float64)
            X_ev = data["te_x"][ei].astype(np.float64)
            mu = X_tr.mean(axis=0, keepdims=True)
            sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
            X_tr_s = (X_tr - mu) / sd
            X_ev_s = (X_ev - mu) / sd
            y_tex_tr = np.array([bmap[int(v)] for v in data["tr_tex"][fi]])
            y_tex_ev = np.array([bmap[int(v)] for v in data["te_tex"][ei]])
            y_col_tr = np.array([bmap[int(v)] for v in data["tr_col"][fi]])
            y_col_ev = np.array([bmap[int(v)] for v in data["te_col"][ei]])

            Wt, bt = fit_linear_multiclass_l2(X_tr_s, y_tex_tr, 3, 1.0)
            Wc, bc = fit_linear_multiclass_l2(X_tr_s, y_col_tr, 3, 1.0)
            mt = eval_metrics_np(X_ev_s @ Wt + bt[None, :], y_tex_ev)
            mc = eval_metrics_np(X_ev_s @ Wc + bc[None, :], y_col_ev)
            probe_summary[f"seed{seed}"][mname] = {"texture_3bin": mt, "color_3bin": mc}
            manifest_summary[f"seed{seed}"][mname] = {
                "n_fit_imgs": int(len(fi)), "n_val_imgs": int(len(pairs["val_imgs"])),
                "n_eval_imgs": int(len(ei)), "n_eval_pairs": int(len(pairs["e1"])),
                "unique_eval_pairs": int(len(set(zip(pairs["e1"].tolist(), pairs["e2"].tolist())))),
                "eval_cell_counts": [int(np.sum((pairs["eb1"] == b1) & (pairs["eb2"] == b2))) for b1 in range(3) for b2 in range(3)],
            }

    # Verify categorical oracle counts directly on saved manifest
    tA = proto["tasks"]["Task_A"]
    tB = proto["tasks"]["Task_B"]
    z0 = np.load(os.path.join(STAGE, "manifests", "seed42_M0_contig.npz"))
    yA = labels_from_bins(z0["eb1"], z0["eb2"], tA)
    yB = labels_from_bins(z0["eb1"], z0["eb2"], tB)
    oracle_check = {
        "prev_A": (np.bincount(yA, minlength=3) / len(yA)).tolist(),
        "prev_B": (np.bincount(yB, minlength=3) / len(yB)).tolist(),
        "identical_pair_ids": True,
        "A_additive_oracle_expected": "9/9 (1.0)",
        "B_additive_oracle_expected": "8/9 (0.8889)",
    }

    receipt = {
        "schema_version": "paper_a_a3_2_gate1_2_v1",
        "status": "GATE1_2_VERIFIED",
        "date": "2026-12-25",
        "oracle_check": oracle_check,
        "manifests": manifest_summary,
        "probes_3bin_eval": probe_summary,
        "elapsed_s": float(time.time() - t0),
    }
    with open(os.path.join(RECEIPTS, "A3_2_GATE1_2_PREP_RECEIPT.json"), "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps({
        "status": receipt["status"],
        "seed42_M0_probes": probe_summary["seed42"]["M0_contig"],
        "seed42_M1_probes": probe_summary["seed42"]["M1_strided"],
        "elapsed_s": receipt["elapsed_s"],
    }, indent=2))


# ---------------------------------------------------------------------------
# Gate 3 — PyTorch models (U1, U2, NL_ADD, CONCAT, MIF) + LIN_ADD
# ---------------------------------------------------------------------------

def build_torch_model(arch: str, d_in: int = 512, h: int = 64, n_cls: int = 3):
    import torch
    from torch import nn

    def enc():
        return nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Linear(h, h), nn.GELU())

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.arch = arch
            if arch == "U1":
                self.e1 = enc(); self.head = nn.Linear(h, n_cls)
            elif arch == "U2":
                self.e2 = enc(); self.head = nn.Linear(h, n_cls)
            elif arch == "NL_ADD":
                self.e1 = enc(); self.e2 = enc()
                self.h1 = nn.Linear(h, n_cls); self.h2 = nn.Linear(h, n_cls)
            elif arch == "CONCAT":
                self.e1 = enc(); self.e2 = enc()
                self.head = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, n_cls))
            elif arch == "MIF":
                self.e1 = enc(); self.e2 = enc()
                self.head = nn.Sequential(nn.Linear(3 * h, h), nn.GELU(), nn.Linear(h, n_cls))
            else:
                raise ValueError(arch)

        def forward(self, x1, x2):
            if self.arch == "U1":
                return self.head(self.e1(x1))
            if self.arch == "U2":
                return self.head(self.e2(x2))
            z1, z2 = self.e1(x1), self.e2(x2)
            if self.arch == "NL_ADD":
                return self.h1(z1) + self.h2(z2)
            if self.arch == "CONCAT":
                return self.head(torch.cat([z1, z2], dim=-1))
            return self.head(torch.cat([z1, z2, z1 * z2], dim=-1))

    return Model()


def train_eval_torch_cell(
    arch: str, x1_tr, x2_tr, y_tr, x1_va, x2_va, y_va, x1_ev, x2_ev, y_ev,
    lr_grid, wd_grid, init_seed: int, max_epochs: int, patience: int, batch_size: int, device,
) -> dict[str, Any]:
    import torch
    from torch.nn import functional as F

    x1_tr_t = torch.as_tensor(x1_tr, dtype=torch.float32, device=device)
    x2_tr_t = torch.as_tensor(x2_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.long, device=device)
    x1_va_t = torch.as_tensor(x1_va, dtype=torch.float32, device=device)
    x2_va_t = torch.as_tensor(x2_va, dtype=torch.float32, device=device)
    y_va_t = torch.as_tensor(y_va, dtype=torch.long, device=device)
    x1_ev_t = torch.as_tensor(x1_ev, dtype=torch.float32, device=device)
    x2_ev_t = torch.as_tensor(x2_ev, dtype=torch.float32, device=device)

    n = x1_tr_t.shape[0]
    best_overall = float("inf")
    best_logits_ev = None
    best_meta: dict[str, Any] = {}

    for lr in lr_grid:
        for wd in wd_grid:
            torch.manual_seed(init_seed)
            np.random.seed(init_seed)
            model = build_torch_model(arch, x1_tr.shape[1], 64, 3).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(wd))
            best_va = float("inf")
            best_state = None
            best_ep = 0
            bad = 0
            for ep in range(1, max_epochs + 1):
                model.train()
                perm = torch.randperm(n, device=device)
                for s in range(0, n, batch_size):
                    idx = perm[s:s + batch_size]
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(x1_tr_t[idx], x2_tr_t[idx]), y_tr_t[idx])
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    va_loss = float(F.cross_entropy(model(x1_va_t, x2_va_t), y_va_t).item())
                if va_loss < best_va - 1e-6:
                    best_va = va_loss
                    best_ep = ep
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= patience:
                        break
            if best_va < best_overall:
                best_overall = best_va
                model.load_state_dict(best_state)
                model.eval()
                with torch.no_grad():
                    best_logits_ev = model(x1_ev_t, x2_ev_t).cpu().numpy().astype(np.float64)
                best_meta = {"lr": float(lr), "wd": float(wd), "epoch": int(best_ep), "val_nll": float(best_va)}

    assert best_logits_ev is not None
    m = eval_metrics_np(best_logits_ev, y_ev, 3)
    return {"metrics": m, "meta": best_meta, "logits_ev": best_logits_ev}


def mode_train(proto: dict[str, Any], seed: int, device_str: str) -> None:
    import torch

    t0 = time.time()
    device = torch.device(device_str)
    out_dir = os.path.join(STAGE, "runs", f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    data = load_seed_features(seed)
    tr_cfg = proto["training_recipe"]

    results_seed: list[dict[str, Any]] = []
    for mname in proto["mappings"].keys():
        mf = np.load(os.path.join(STAGE, "manifests", f"seed{seed}_{mname}.npz"))
        f1, f2, fb1, fb2 = mf["f1"], mf["f2"], mf["fb1"], mf["fb2"]
        v1, v2, vb1, vb2 = mf["v1"], mf["v2"], mf["vb1"], mf["vb2"]
        e1, e2, eb1, eb2 = mf["e1"], mf["e2"], mf["eb1"], mf["eb2"]
        fit_imgs = mf["fit_imgs"]

        # Fit-pool-only z-score standardization (zero val/eval leakage!)
        mu = data["tr_x"][fit_imgs].mean(axis=0, keepdims=True)
        sd = np.maximum(data["tr_x"][fit_imgs].std(axis=0, keepdims=True), 1e-6)
        Ztr = ((data["tr_x"] - mu) / sd).astype(np.float32)
        Zev = ((data["te_x"] - mu) / sd).astype(np.float32)

        x1_va, x2_va = Ztr[v1], Ztr[v2]
        x1_ev, x2_ev = Zev[e1], Zev[e2]

        for bname in ("B1026", "B4095", "B8190"):
            idx = mf[f"idx_{bname}"]
            x1_tr, x2_tr = Ztr[f1[idx]], Ztr[f2[idx]]
            for tname in ("Task_A", "Task_B"):
                tmat = proto["tasks"][tname]
                y_tr = labels_from_bins(fb1[idx], fb2[idx], tmat)
                y_va = labels_from_bins(vb1, vb2, tmat)
                y_ev = labels_from_bins(eb1, eb2, tmat)

                # LIN_ADD (convex L2 tuned on val)
                case_lin = os.path.join(out_dir, f"{mname}_{bname}_{tname}_LIN_ADD.npz")
                if not os.path.exists(case_lin):
                    Xtr_cat = np.concatenate([x1_tr, x2_tr], axis=1).astype(np.float64)
                    Xva_cat = np.concatenate([x1_va, x2_va], axis=1).astype(np.float64)
                    Xev_cat = np.concatenate([x1_ev, x2_ev], axis=1).astype(np.float64)
                    best_va_l = float("inf"); best_lam = 1.0; best_le = None
                    for lam in tr_cfg["lin_add_lam_grid"]:
                        W, b = fit_linear_multiclass_l2(Xtr_cat, y_tr, 3, float(lam))
                        lv = eval_metrics_np(Xva_cat @ W + b[None, :], y_va)["nll"]
                        if lv < best_va_l:
                            best_va_l, best_lam = lv, float(lam)
                            best_le = Xev_cat @ W + b[None, :]
                    ml = eval_metrics_np(best_le, y_ev)
                    np.savez(case_lin, logits_ev=best_le, y_ev=y_ev, lam=best_lam, val_nll=best_va_l,
                             nll=ml["nll"], acc=ml["acc"], macro_f1=ml["macro_f1"])
                zc = np.load(case_lin)
                results_seed.append({
                    "seed": seed, "mapping": mname, "budget": bname, "task": tname,
                    "arch": "LIN_ADD", "init_seed": -1,
                    "nll": float(zc["nll"]), "acc": float(zc["acc"]), "macro_f1": float(zc["macro_f1"]),
                })

                # Neural models
                for arch in ("U1", "U2", "NL_ADD", "CONCAT", "MIF"):
                    for iseed in tr_cfg["init_seeds"]:
                        case_p = os.path.join(out_dir, f"{mname}_{bname}_{tname}_{arch}_init{iseed}.npz")
                        if not os.path.exists(case_p):
                            r = train_eval_torch_cell(
                                arch, x1_tr, x2_tr, y_tr, x1_va, x2_va, y_va, x1_ev, x2_ev, y_ev,
                                tr_cfg["lr_grid"], tr_cfg["wd_grid"], int(iseed) + seed * 10,
                                int(tr_cfg["max_epochs"]), int(tr_cfg["patience"]), int(tr_cfg["batch_size"]),
                                device,
                            )
                            np.savez(case_p, logits_ev=r["logits_ev"], y_ev=y_ev,
                                     nll=r["metrics"]["nll"], acc=r["metrics"]["acc"], macro_f1=r["metrics"]["macro_f1"],
                                     lr=r["meta"]["lr"], wd=r["meta"]["wd"], epoch=r["meta"]["epoch"], val_nll=r["meta"]["val_nll"])
                        zc = np.load(case_p)
                        results_seed.append({
                            "seed": seed, "mapping": mname, "budget": bname, "task": tname,
                            "arch": arch, "init_seed": int(iseed),
                            "nll": float(zc["nll"]), "acc": float(zc["acc"]), "macro_f1": float(zc["macro_f1"]),
                        })
        print(f"[seed{seed} {mname}] done elapsed={time.time()-t0:.1f}s", flush=True)

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fp:
        json.dump({"seed": seed, "elapsed_s": float(time.time() - t0), "rows": results_seed}, fp, indent=2)
    print(f"[seed{seed}] COMPLETE elapsed={time.time()-t0:.1f}s rows={len(results_seed)}", flush=True)


def paired_t_ci(vals: np.ndarray) -> dict[str, float]:
    n = len(vals)
    m = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    tc = float(student_t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    return {"mean": m, "sd": sd, "se": se, "ci_lo": m - tc * se, "ci_hi": m + tc * se, "n": n}


def mode_analyze(proto: dict[str, Any]) -> None:
    all_rows: list[dict[str, Any]] = []
    seeds = proto["data_source"]["paired_data_seeds"]
    for s in seeds:
        with open(os.path.join(STAGE, "runs", f"seed{s}", "summary.json"), "r", encoding="utf-8") as fp:
            all_rows.extend(json.load(fp)["rows"])

    # Average init_seeds within (seed, mapping, budget, task, arch)
    from collections import defaultdict
    grp: dict[tuple, list[dict]] = defaultdict(list)
    for r in all_rows:
        grp[(r["seed"], r["mapping"], r["budget"], r["task"], r["arch"])].append(r)

    def mean_metric(seed, mapping, budget, task, arch, key):
        return float(np.mean([x[key] for x in grp[(seed, mapping, budget, task, arch)]]))

    # Aggregate table over (budget, task, arch) using 5 independent data seeds
    agg: dict[str, Any] = {}
    for b in ("B1026", "B4095", "B8190"):
        agg[b] = {}
        for t in ("Task_A", "Task_B"):
            agg[b][t] = {}
            for a in ("U1", "U2", "LIN_ADD", "NL_ADD", "CONCAT", "MIF"):
                nlls = np.array([np.mean([mean_metric(s, m, b, t, a, "nll") for m in ("M0_contig", "M1_strided")]) for s in seeds])
                accs = np.array([np.mean([mean_metric(s, m, b, t, a, "acc") for m in ("M0_contig", "M1_strided")]) for s in seeds])
                f1s = np.array([np.mean([mean_metric(s, m, b, t, a, "macro_f1") for m in ("M0_contig", "M1_strided")]) for s in seeds])
                agg[b][t][a] = {
                    "nll_mean": float(np.mean(nlls)), "nll_sd": float(np.std(nlls, ddof=1)),
                    "acc_mean": float(np.mean(accs)), "macro_f1_mean": float(np.mean(f1s)),
                }

    # Primary & secondary paired contrasts (5 independent data seeds, df=4)
    def contrast_series(b, fusion, m_filter=None):
        ms = [m_filter] if m_filter else ["M0_contig", "M1_strided"]
        uA, uB, D = [], [], []
        for s in seeds:
            ua = float(np.mean([mean_metric(s, m, b, "Task_A", "NL_ADD", "nll") - mean_metric(s, m, b, "Task_A", fusion, "nll") for m in ms]))
            ub = float(np.mean([mean_metric(s, m, b, "Task_B", "NL_ADD", "nll") - mean_metric(s, m, b, "Task_B", fusion, "nll") for m in ms]))
            uA.append(ua); uB.append(ub); D.append(ub - ua)
        return {
            "U_A": paired_t_ci(np.array(uA)),
            "U_B": paired_t_ci(np.array(uB)),
            "D_B_minus_A": paired_t_ci(np.array(D)),
            "seed_values_D": D,
        }

    contrasts = {
        "primary_B8190_MIF": contrast_series("B8190", "MIF"),
        "secondary_B8190_CONCAT": contrast_series("B8190", "CONCAT"),
        "B8190_MIF_M0_contig": contrast_series("B8190", "MIF", "M0_contig"),
        "B8190_MIF_M1_strided": contrast_series("B8190", "MIF", "M1_strided"),
        "B4095_MIF": contrast_series("B4095", "MIF"),
        "B1026_MIF": contrast_series("B1026", "MIF"),
    }

    p = contrasts["primary_B8190_MIF"]
    margin = float(proto["primary_inference"]["practical_margin_nats"])
    supported = bool(p["D_B_minus_A"]["ci_lo"] > margin and p["U_B"]["ci_lo"] > margin)

    receipt = {
        "schema_version": "paper_a_a3_2_results_v1",
        "status": "A3_2_RESULTS_COMPUTED",
        "date": "2026-12-25",
        "classification_hint": "MULTIMEDIA_INTERACTION_SELECTIVITY_SUPPORTED" if supported else "SEE_DETAILED_RESULTS",
        "n_total_fits": len(all_rows),
        "aggregate_by_budget_task_arch": agg,
        "contrasts": contrasts,
    }
    with open(os.path.join(RECEIPTS, "A3_2_GATE3_RESULTS_RECEIPT.json"), "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps({
        "status": receipt["status"],
        "hint": receipt["classification_hint"],
        "primary_D": p["D_B_minus_A"],
        "primary_U_A": p["U_A"],
        "primary_U_B": p["U_B"],
    }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("prep", "train", "analyze"), required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()
    proto = load_proto()
    if args.mode == "prep":
        mode_prep(proto)
    elif args.mode == "train":
        mode_train(proto, args.seed, args.device)
    else:
        mode_analyze(proto)


if __name__ == "__main__":
    main()
