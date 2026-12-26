"""A3-2R Sampling Correction & 10-Seed Robustness Replication (CoMM raw 512-d).

Corrections over A3-2:
  1. Randomly permutes pairs independently inside each 3x3 cell BEFORE nested
     prefix selection (fixing A3-2's lexicographical sorted() prefix bias that
     restricted B1026 modality-1 coverage to 13.2% vs 50.6%).
  2. Excludes identical-image pairs (i == j) in fit, val, and eval (primary mode
     `perm_no_self`); also supports `perm_only` sensitivity allowing i == j.
  3. Explicitly renames historical custom [z1, z2, z1*z2] MLP as `MIF_CUSTOM`
     (distinct from official MultiBench MultiplicativeInteractions2Modal).
  4. Reports original 5 seeds, new replication 5 seeds, and all 10 seeds
     separately, plus DIRECT paired budget contrasts D(B8190)-D(B1026), etc.

Private stage outside Git: acmmm-data/paper_a-a3_2r/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROTO_PATH = os.path.join(WORKTREE, "acmmm/paper_a/A3_2R_FROZEN_PROTOCOL.json")
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
DATA_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
COMM_DIR = os.path.join(DATA_ROOT, "paper_a-a2s4/features")
STAGE = os.path.join(DATA_ROOT, "paper_a-a3_2r")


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


def build_corrected_manifest(
    data: dict[str, Any], seed: int, map_name: str, bin_map: dict[str, int],
    proto: dict[str, Any], *, exclude_self: bool = True,
) -> dict[str, Any]:
    mode_tag = "noself" if exclude_self else "withself"
    rng = np.random.default_rng(20263250 + seed + (0 if map_name == "M0_contig" else 77777) + (0 if exclude_self else 33333))
    bmap = {int(k): int(v) for k, v in bin_map.items()}
    kept = set(bmap.keys())

    tr_idx = np.where([int(t) in kept and int(c) in kept for t, c in zip(data["tr_tex"], data["tr_col"])])[0]
    te_idx = np.where([int(t) in kept and int(c) in kept for t, c in zip(data["te_tex"], data["te_col"])])[0]

    perm = rng.permutation(tr_idx)
    n_fit = int(round(0.75 * len(perm)))
    fit_imgs = np.sort(perm[:n_fit])
    val_imgs = np.sort(perm[n_fit:])
    eval_imgs = np.sort(te_idx)

    assert len(set(fit_imgs) & set(val_imgs)) == 0
    assert len(set(data["tr_fn"][fit_imgs]) & set(data["te_fn"][eval_imgs])) == 0
    assert len(set(data["tr_fn"][val_imgs]) & set(data["te_fn"][eval_imgs])) == 0

    def sample_cell_random(img_pool: np.ndarray, is_test: bool, per_cell: int):
        tex_arr = data["te_tex"] if is_test else data["tr_tex"]
        col_arr = data["te_col"] if is_test else data["tr_col"]
        b1_pool = {b: [int(i) for i in img_pool if bmap[int(tex_arr[i])] == b] for b in range(3)}
        b2_pool = {b: [int(i) for i in img_pool if bmap[int(col_arr[i])] == b] for b in range(3)}
        p1, p2, bb1, bb2 = [], [], [], []
        for b1 in range(3):
            for b2 in range(3):
                c1, c2 = b1_pool[b1], b2_pool[b2]
                seen: set[tuple[int, int]] = set()
                chosen: list[tuple[int, int]] = []
                while len(chosen) < per_cell:
                    i = c1[int(rng.integers(0, len(c1)))]
                    j = c2[int(rng.integers(0, len(c2)))]
                    if exclude_self and i == j:
                        continue
                    if (i, j) not in seen:
                        seen.add((i, j))
                        chosen.append((i, j))
                # Randomly permute WITHIN each cell (NO lexicographical sorting!)
                order = rng.permutation(len(chosen))
                for k in order:
                    i, j = chosen[int(k)]
                    p1.append(i); p2.append(j); bb1.append(b1); bb2.append(b2)
        return (
            np.array(p1, dtype=np.int64), np.array(p2, dtype=np.int64),
            np.array(bb1, dtype=np.int64), np.array(bb2, dtype=np.int64),
        )

    f1, f2, fb1, fb2 = sample_cell_random(fit_imgs, False, int(proto["budgets"]["B8190"]))
    v1, v2, vb1, vb2 = sample_cell_random(val_imgs, False, int(proto["budgets"]["val_per_cell"]))
    e1, e2, eb1, eb2 = sample_cell_random(eval_imgs, True, int(proto["budgets"]["eval_per_cell"]))

    nested_idx: dict[str, np.ndarray] = {}
    for bname in ("B1026", "B4095", "B8190"):
        per_c = int(proto["budgets"][bname])
        idxs = []
        for b1 in range(3):
            for b2 in range(3):
                c_idx = np.where((fb1 == b1) & (fb2 == b2))[0]
                idxs.append(c_idx[:per_c])
        nested_idx[bname] = np.concatenate(idxs)

    return {
        "mode_tag": mode_tag,
        "fit_imgs": fit_imgs, "val_imgs": val_imgs, "eval_imgs": eval_imgs,
        "f1": f1, "f2": f2, "fb1": fb1, "fb2": fb2,
        "v1": v1, "v2": v2, "vb1": vb1, "vb2": vb2,
        "e1": e1, "e2": e2, "eb1": eb1, "eb2": eb2,
        "nested_idx": nested_idx,
    }


def mode_prep(proto: dict[str, Any]) -> None:
    t0 = time.time()
    os.makedirs(os.path.join(STAGE, "manifests"), exist_ok=True)
    os.makedirs(RECEIPTS, exist_ok=True)
    cov_rows: list[dict[str, Any]] = []

    for seed in proto["data_cohorts"]["all_10_seeds"]:
        data = load_seed_features(int(seed))
        for mname, mcfg in proto["mappings"].items():
            pairs = build_corrected_manifest(data, int(seed), mname, mcfg["bin_map"], proto, exclude_self=True)
            out_npz = os.path.join(STAGE, "manifests", f"perm_no_self_seed{seed}_{mname}.npz")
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
            fit_n = len(pairs["fit_imgs"])
            for b in ("B1026", "B4095", "B8190"):
                idx = pairs["nested_idx"][b]
                cov_rows.append({
                    "mode": "perm_no_self", "seed": int(seed), "mapping": mname, "budget": b,
                    "u1_frac": len(set(pairs["f1"][idx].tolist())) / fit_n,
                    "u2_frac": len(set(pairs["f2"][idx].tolist())) / fit_n,
                    "same_img": int(np.sum(pairs["f1"][idx] == pairs["f2"][idx])),
                })

    # Sensitivity manifests: perm_only on original 5 seeds x M0_contig (allowing i == j)
    for seed in proto["data_cohorts"]["original_5_seeds"]:
        data = load_seed_features(int(seed))
        pairs = build_corrected_manifest(data, int(seed), "M0_contig", proto["mappings"]["M0_contig"]["bin_map"], proto, exclude_self=False)
        out_npz = os.path.join(STAGE, "manifests", f"perm_only_seed{seed}_M0_contig.npz")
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

    cov_summary = {}
    for b in ("B1026", "B4095", "B8190"):
        sub = [r for r in cov_rows if r["budget"] == b]
        cov_summary[b] = {
            "mean_u1_frac": float(np.mean([r["u1_frac"] for r in sub])),
            "mean_u2_frac": float(np.mean([r["u2_frac"] for r in sub])),
            "max_same_img": int(max(r["same_img"] for r in sub)),
        }
    receipt = {
        "schema_version": "paper_a_a3_2r_prep_v1",
        "status": "A3_2R_PREP_VERIFIED",
        "date": "2026-12-26",
        "coverage_perm_no_self": cov_summary,
        "elapsed_s": float(time.time() - t0),
    }
    with open(os.path.join(RECEIPTS, "A3_2R_GATE1_2_PREP_RECEIPT.json"), "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps(receipt, indent=2))


def fit_linear_multiclass_l2(X: np.ndarray, y: np.ndarray, n_cls: int, lam: float):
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
    return res.x[:d * n_cls].reshape(d, n_cls), res.x[d * n_cls:]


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
        d = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / d) if d > 0.0 else 0.0)
    return {"nll": nll, "acc": acc, "macro_f1": float(np.mean(f1s))}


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
            elif arch == "MIF_CUSTOM":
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


def train_eval_torch_cell(arch, x1_tr, x2_tr, y_tr, x1_va, x2_va, y_va, x1_ev, x2_ev, y_ev,
                          lr_grid, wd_grid, init_seed, max_epochs, patience, batch_size, device):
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
    best_overall = float("inf"); best_logits_ev = None; best_meta = {}
    for lr in lr_grid:
        for wd in wd_grid:
            torch.manual_seed(init_seed)
            np.random.seed(init_seed)
            model = build_torch_model(arch, x1_tr.shape[1], 64, 3).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(wd))
            best_va = float("inf"); best_state = None; best_ep = 0; bad = 0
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
                    best_va = va_loss; best_ep = ep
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
    return {"metrics": eval_metrics_np(best_logits_ev, y_ev, 3), "meta": best_meta, "logits_ev": best_logits_ev}


def mode_train(proto: dict[str, Any], seed: int, device_str: str, mode_tag: str, mappings: list[str]) -> None:
    import torch
    t0 = time.time()
    device = torch.device(device_str)
    out_dir = os.path.join(STAGE, "runs", mode_tag, f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    data = load_seed_features(seed)
    tr_cfg = proto["training_recipe"]
    rows = []
    for mname in mappings:
        mf = np.load(os.path.join(STAGE, "manifests", f"{mode_tag}_seed{seed}_{mname}.npz"))
        f1, f2, fb1, fb2 = mf["f1"], mf["f2"], mf["fb1"], mf["fb2"]
        v1, v2, vb1, vb2 = mf["v1"], mf["v2"], mf["vb1"], mf["vb2"]
        e1, e2, eb1, eb2 = mf["e1"], mf["e2"], mf["eb1"], mf["eb2"]
        fit_imgs = mf["fit_imgs"]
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
                tm = np.asarray(proto["tasks"][tname], dtype=np.int64)
                y_tr = tm[fb1[idx], fb2[idx]]
                y_va = tm[vb1, vb2]
                y_ev = tm[eb1, eb2]
                case_lin = os.path.join(out_dir, f"{mname}_{bname}_{tname}_LIN_ADD.npz")
                if not os.path.exists(case_lin):
                    Xtr_c = np.concatenate([x1_tr, x2_tr], axis=1).astype(np.float64)
                    Xva_c = np.concatenate([x1_va, x2_va], axis=1).astype(np.float64)
                    Xev_c = np.concatenate([x1_ev, x2_ev], axis=1).astype(np.float64)
                    best_vl = float("inf"); best_lam = 1.0; best_le = None
                    for lam in tr_cfg["lin_add_lam_grid"]:
                        W, b = fit_linear_multiclass_l2(Xtr_c, y_tr, 3, float(lam))
                        lv = eval_metrics_np(Xva_c @ W + b[None, :], y_va)["nll"]
                        if lv < best_vl:
                            best_vl, best_lam, best_le = lv, float(lam), Xev_c @ W + b[None, :]
                    ml = eval_metrics_np(best_le, y_ev)
                    np.savez(case_lin, logits_ev=best_le, y_ev=y_ev, lam=best_lam, val_nll=best_vl,
                             nll=ml["nll"], acc=ml["acc"], macro_f1=ml["macro_f1"])
                zc = np.load(case_lin)
                rows.append({"mode": mode_tag, "seed": seed, "mapping": mname, "budget": bname, "task": tname,
                             "arch": "LIN_ADD", "init_seed": -1,
                             "nll": float(zc["nll"]), "acc": float(zc["acc"]), "macro_f1": float(zc["macro_f1"])})
                for arch in ("U1", "U2", "NL_ADD", "CONCAT", "MIF_CUSTOM"):
                    for iseed in tr_cfg["init_seeds"]:
                        cp = os.path.join(out_dir, f"{mname}_{bname}_{tname}_{arch}_init{iseed}.npz")
                        if not os.path.exists(cp):
                            r = train_eval_torch_cell(
                                arch, x1_tr, x2_tr, y_tr, x1_va, x2_va, y_va, x1_ev, x2_ev, y_ev,
                                tr_cfg["lr_grid"], tr_cfg["wd_grid"], int(iseed) + seed * 10,
                                int(tr_cfg["max_epochs"]), int(tr_cfg["patience"]), int(tr_cfg["batch_size"]), device,
                            )
                            np.savez(cp, logits_ev=r["logits_ev"], y_ev=y_ev,
                                     nll=r["metrics"]["nll"], acc=r["metrics"]["acc"], macro_f1=r["metrics"]["macro_f1"],
                                     lr=r["meta"]["lr"], wd=r["meta"]["wd"], epoch=r["meta"]["epoch"], val_nll=r["meta"]["val_nll"])
                        zc = np.load(cp)
                        rows.append({"mode": mode_tag, "seed": seed, "mapping": mname, "budget": bname, "task": tname,
                                     "arch": arch, "init_seed": int(iseed),
                                     "nll": float(zc["nll"]), "acc": float(zc["acc"]), "macro_f1": float(zc["macro_f1"])})
        print(f"[{mode_tag} seed{seed} {mname}] done elapsed={time.time()-t0:.1f}s", flush=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fp:
        json.dump({"mode": mode_tag, "seed": seed, "elapsed_s": float(time.time() - t0), "rows": rows}, fp, indent=2)
    print(f"[{mode_tag} seed{seed}] COMPLETE elapsed={time.time()-t0:.1f}s rows={len(rows)}", flush=True)


def paired_t_ci(vals: list[float] | np.ndarray) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    n = a.size
    m = float(np.mean(a))
    sd = float(np.std(a, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    tc = float(student_t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    return {"mean": m, "sd": sd, "se": se, "ci_lo": m - tc * se, "ci_hi": m + tc * se, "n": int(n)}


def mode_analyze(proto: dict[str, Any]) -> None:
    cohorts = {
        "original_5": proto["data_cohorts"]["original_5_seeds"],
        "replication_5": proto["data_cohorts"]["new_replication_5_seeds"],
        "all_10": proto["data_cohorts"]["all_10_seeds"],
    }
    grp: dict[tuple, list[dict]] = defaultdict(list)
    for s in cohorts["all_10"]:
        with open(os.path.join(STAGE, "runs", "perm_no_self", f"seed{s}", "summary.json"), "r", encoding="utf-8") as fp:
            for r in json.load(fp)["rows"]:
                grp[("perm_no_self", r["seed"], r["mapping"], r["budget"], r["task"], r["arch"])].append(r)
    for s in cohorts["original_5"]:
        with open(os.path.join(STAGE, "runs", "perm_only", f"seed{s}", "summary.json"), "r", encoding="utf-8") as fp:
            for r in json.load(fp)["rows"]:
                grp[("perm_only", r["seed"], r["mapping"], r["budget"], r["task"], r["arch"])].append(r)

    def mm(mode, s, m, b, t, a, k="nll"):
        return float(np.mean([x[k] for x in grp[(mode, s, m, b, t, a)]]))

    def cseries(mode, seeds, b, fus, ms=("M0_contig", "M1_strided")):
        uA, uB, D = [], [], []
        for s in seeds:
            ua = float(np.mean([mm(mode, s, m, b, "Task_A", "NL_ADD") - mm(mode, s, m, b, "Task_A", fus) for m in ms]))
            ub = float(np.mean([mm(mode, s, m, b, "Task_B", "NL_ADD") - mm(mode, s, m, b, "Task_B", fus) for m in ms]))
            uA.append(ua); uB.append(ub); D.append(ub - ua)
        return {"U_A": paired_t_ci(uA), "U_B": paired_t_ci(uB), "D": paired_t_ci(D), "seed_D": D}

    contrasts: dict[str, Any] = {}
    for cname, seeds in cohorts.items():
        contrasts[cname] = {
            "B1026_MIF_CUSTOM": cseries("perm_no_self", seeds, "B1026", "MIF_CUSTOM"),
            "B4095_MIF_CUSTOM": cseries("perm_no_self", seeds, "B4095", "MIF_CUSTOM"),
            "B8190_MIF_CUSTOM": cseries("perm_no_self", seeds, "B8190", "MIF_CUSTOM"),
            "B8190_CONCAT": cseries("perm_no_self", seeds, "B8190", "CONCAT"),
            "B8190_MIF_CUSTOM_M0": cseries("perm_no_self", seeds, "B8190", "MIF_CUSTOM", ("M0_contig",)),
            "B8190_MIF_CUSTOM_M1": cseries("perm_no_self", seeds, "B8190", "MIF_CUSTOM", ("M1_strided",)),
        }
        # Direct paired budget contrasts D(b2) - D(b1)
        d1 = np.array(contrasts[cname]["B1026_MIF_CUSTOM"]["seed_D"])
        d4 = np.array(contrasts[cname]["B4095_MIF_CUSTOM"]["seed_D"])
        d8 = np.array(contrasts[cname]["B8190_MIF_CUSTOM"]["seed_D"])
        contrasts[cname]["budget_diff_B8190_minus_B1026"] = paired_t_ci(d8 - d1)
        contrasts[cname]["budget_diff_B4095_minus_B1026"] = paired_t_ci(d4 - d1)
        contrasts[cname]["budget_diff_B8190_minus_B4095"] = paired_t_ci(d8 - d4)

    # Sensitivity: perm_only vs perm_no_self on original_5 M0_contig
    sens_perm_only = {
        b: cseries("perm_only", cohorts["original_5"], b, "MIF_CUSTOM", ("M0_contig",))
        for b in ("B1026", "B4095", "B8190")
    }

    # Aggregate table for all_10
    agg_10: dict[str, Any] = {}
    for b in ("B1026", "B4095", "B8190"):
        agg_10[b] = {}
        for t in ("Task_A", "Task_B"):
            agg_10[b][t] = {}
            for a in ("U1", "U2", "LIN_ADD", "NL_ADD", "CONCAT", "MIF_CUSTOM"):
                nlls = [float(np.mean([mm("perm_no_self", s, m, b, t, a, "nll") for m in ("M0_contig", "M1_strided")])) for s in cohorts["all_10"]]
                accs = [float(np.mean([mm("perm_no_self", s, m, b, t, a, "acc") for m in ("M0_contig", "M1_strided")])) for s in cohorts["all_10"]]
                agg_10[b][t][a] = {"nll_mean": float(np.mean(nlls)), "nll_sd": float(np.std(nlls, ddof=1)), "acc_mean": float(np.mean(accs))}

    receipt = {
        "schema_version": "paper_a_a3_2r_results_v1",
        "status": "A3_2R_RESULTS_COMPUTED",
        "date": "2026-12-26",
        "cohorts": contrasts,
        "sensitivity_perm_only_M0_orig5": sens_perm_only,
        "aggregate_all_10": agg_10,
    }
    with open(os.path.join(RECEIPTS, "A3_2R_GATE2_RESULTS_RECEIPT.json"), "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps({
        "all_10_B8190_MIF": contrasts["all_10"]["B8190_MIF_CUSTOM"]["D"],
        "orig_5_B8190_MIF": contrasts["original_5"]["B8190_MIF_CUSTOM"]["D"],
        "repl_5_B8190_MIF": contrasts["replication_5"]["B8190_MIF_CUSTOM"]["D"],
        "all_10_B8190_CONCAT": contrasts["all_10"]["B8190_CONCAT"]["D"],
        "all_10_d8_minus_d1": contrasts["all_10"]["budget_diff_B8190_minus_B1026"],
    }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("prep", "train", "analyze"), required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--tag", choices=("perm_no_self", "perm_only"), default="perm_no_self")
    ap.add_argument("--mappings", type=str, default="M0_contig,M1_strided")
    args = ap.parse_args()
    proto = load_proto()
    if args.mode == "prep":
        mode_prep(proto)
    elif args.mode == "train":
        mode_train(proto, args.seed, args.device, args.tag, [x for x in args.mappings.split(",") if x])
    else:
        mode_analyze(proto)


if __name__ == "__main__":
    main()
