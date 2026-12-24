"""A2-S7E Gate 2: Strict-budget matched model experiment runner.

Runs ALL primary d32 models on identical strict-budget pools P_B (union <= B):
  - PREV, U1_LIN, U2_LIN, LIN_ADD, NL_ADD
  - BILIN_FULL_CVX (global L2 Frobenius, exact SciPy L-BFGS-B)
  - BILIN_SEP_CVX (separate lam_add / lam_int Frobenius, exact SciPy L-BFGS-B)
  - BILIN_GRAD (un-factorized gradient-trained Adam control on EXACT SAME objective)
  - BILIN_RANK_2, BILIN_RANK_4, BILIN_RANK_8, BILIN_RANK_16 (factor-norm = nuclear norm)
  - BILIN_FULL_FAC (r=32 factorized bilinear, factor-norm = nuclear norm)
  - CONCAT, RES, LRTF, MIF (expressive matched-encoder neural fusion, 3 init seeds)
  - MIF_FIXED_ENC at prespecified rep-diag budgets {1024, 4096, 8192}

Computes exact D1/D2 EMAP at prespecified budgets {512, 2048, 8192} (without
outcome-based selection). Saves private predictions/checkpoints under
paper_a-a2s7e/ for full zero-import replay. Skips completed cases on resume.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit, logsumexp, softmax
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F

from acmmm.paper_a import a2s7e_common as c
from acmmm.paper_a import a2s7e_models as M
from acmmm.paper_a import a2s7e_strict_data as sd


def _metrics_from_eta(eta: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    eta = np.asarray(eta, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    nll = float(np.mean(logsumexp(eta, axis=1) - eta[np.arange(y.size), y]))
    p1 = softmax(eta, axis=1)[:, 1]
    pred = (p1 >= 0.5).astype(np.int64)
    pos, neg = y == 1, y == 0
    rec_p = float(np.mean(pred[pos] == 1)) if pos.any() else 0.0
    rec_n = float(np.mean(pred[neg] == 0)) if neg.any() else 0.0
    bacc = 0.5 * (rec_p + rec_n)
    brier = float(np.mean((p1 - y) ** 2))
    auroc = float(roc_auc_score(y, p1)) if len(np.unique(y)) == 2 else None
    auprc = float(average_precision_score(y, p1)) if len(np.unique(y)) == 2 else None
    # Calibration slope/intercept (Newton)
    pc = np.clip(p1, 1e-12, 1.0 - 1e-12)
    z = np.log(pc / (1.0 - pc))
    a, b = 0.0, 1.0
    for _ in range(50):
        q = expit(a + b * z)
        w = q * (1.0 - q)
        g0, g1 = float(np.sum(q - y)), float(np.sum((q - y) * z))
        if max(abs(g0), abs(g1)) < 1e-7:
            break
        h00, h01, h11 = float(np.sum(w)) + 1e-10, float(np.sum(w * z)), float(np.sum(w * z * z)) + 1e-10
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-24:
            break
        a += (-g0 * h11 + g1 * h01) / det
        b += (-g1 * h00 + g0 * h01) / det
    return {
        "nll": nll, "auroc": auroc, "auprc": auprc, "balanced_accuracy": bacc,
        "positive_recall": rec_p, "predicted_positive_rate": float(np.mean(pred == 1)),
        "brier": brier,
        "calibration_intercept": float(a) if math.isfinite(a) else None,
        "calibration_slope": float(b) if math.isfinite(b) else None,
    }


def _train_neural(
    arch: str, X1: np.ndarray, X2: np.ndarray, y: np.ndarray,
    lr: float, wd: float, init_seed: int, *,
    epochs: int, V1: np.ndarray | None = None, V2: np.ndarray | None = None, vy: np.ndarray | None = None,
    max_epochs: int = 200, patience: int = 30, batch_size: int = 256,
    device: torch.device, freeze_encoders: bool = False,
) -> dict[str, Any]:
    torch.manual_seed(int(init_seed))
    np.random.seed(int(init_seed))
    model = M.NeuralFusion(arch, d=c.DIM, h=64, hf=128, lrtf_rank=16, lrtf_out=32, mif_out=16,
                           freeze_encoders=freeze_encoders, device=device).to(device)
    tx1 = torch.as_tensor(X1, dtype=torch.float32, device=device)
    tx2 = torch.as_tensor(X2, dtype=torch.float32, device=device)
    ty = torch.as_tensor(y, dtype=torch.int64, device=device)
    n = int(y.size)
    bs = min(int(batch_size), n)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(wd))
    rng_b = torch.Generator(device="cpu").manual_seed(int(init_seed) + 777)

    has_val = V1 is not None and V2 is not None and vy is not None
    if has_val:
        vx1 = torch.as_tensor(V1, dtype=torch.float32, device=device)
        vx2 = torch.as_tensor(V2, dtype=torch.float32, device=device)
        vyt = torch.as_tensor(vy, dtype=torch.int64, device=device)
        loops = int(max_epochs)
    else:
        loops = int(epochs)

    best_v = float("inf"); best_ep = 0; best_st = None
    first_loss = None; final_loss = None
    for ep in range(1, loops + 1):
        model.train()
        perm = torch.randperm(n, generator=rng_b)
        ep_l = 0.0
        for s in range(0, n, bs):
            idx = perm[s:s + bs].to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(tx1[idx], tx2[idx]), ty[idx])
            loss.backward()
            opt.step()
            ep_l += float(loss.detach().item()) * int(idx.numel())
        lv = ep_l / n
        if first_loss is None:
            first_loss = lv
        final_loss = lv
        if has_val:
            model.eval()
            with torch.no_grad():
                vlog = model(vx1, vx2)
                vlog = vlog - vlog.mean(dim=-1, keepdim=True)
                vn = float(F.cross_entropy(vlog, vyt).item())
            if vn < best_v - 1e-12:
                best_v, best_ep = vn, ep
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep - best_ep >= int(patience):
                break
    if has_val and best_st is not None:
        model.load_state_dict(best_st)
    return {
        "model": model, "best_epoch": int(best_ep if has_val else epochs),
        "best_val_nll": float(best_v) if has_val else None,
        "first_train_loss": float(first_loss), "final_train_loss": float(final_loss),
    }


def _eval_neural(model: nn.Module, Z1: np.ndarray, Z2: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        eta = model(torch.as_tensor(Z1, dtype=torch.float32, device=device),
                    torch.as_tensor(Z2, dtype=torch.float32, device=device))
        eta = eta - eta.mean(dim=-1, keepdim=True)
    return eta.cpu().numpy().astype(np.float64)


def run_case(seed: int, B: int, stage: Path, device: torch.device) -> dict[str, Any]:
    out_dir = stage / "runs_v1" / f"B{B}"
    out_path = out_dir / f"seed{seed}.json"
    if out_path.is_file():
        cached = c.read_json(out_path)
        if cached.get("status") == "complete" and cached.get("seed") == seed and cached.get("budget") == B:
            return cached

    t0 = time.time()
    sp = sd.StrictSeedPool(seed, max_budget=max(c.BUDGETS))
    data = sp.prepare_strict_budget(B, c.DIM)
    Z1_tr, Z2_tr, y_tr = data["Z1_train"], data["Z2_train"], data["y_train"]
    Z1_ev, Z2_ev, y_ev = data["Z1_eval"], data["Z2_eval"], data["y_eval"]
    elig = [f for f in data["inner"] if f["eligible"]]
    do_emap = B in c.EMAP_BUDGETS

    ckpt_dir = stage / "checkpoints_v1" / f"B{B}_seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    models_out: dict[str, Any] = {}

    # 1. PREV baseline
    t_m = time.time()
    p0 = float(np.clip(y_tr.mean(), 1e-6, 1.0 - 1e-6))
    eta_prev = np.column_stack([np.full(y_ev.size, -0.5 * math.log(p0 / (1 - p0))),
                                np.full(y_ev.size, 0.5 * math.log(p0 / (1 - p0)))])
    models_out["PREV"] = {"metrics": _metrics_from_eta(eta_prev, y_ev), "train_s": float(time.time() - t_m)}

    # 2. Convex baselines: U1_LIN, U2_LIN, LIN_ADD, BILIN_FULL_CVX
    for name, mode in [("U1_LIN", "u1"), ("U2_LIN", "u2"), ("LIN_ADD", "add"), ("BILIN_FULL_CVX", "bilinear")]:
        t_m = time.time()
        if elig:
            scores = []
            for lam in c.BILIN_LAM_GRID:
                fvs = []
                for fd in elig:
                    fit = M.fit_bilinear_cvx(fd["Z1_train"], fd["Z2_train"], fd["y_train"], lam_add=lam, mode=mode)
                    fvs.append(_metrics_from_eta(M.predict_bilinear_eta(fit, fd["Z1_val"], fd["Z2_val"]), fd["y_val"])["nll"])
                scores.append((float(np.mean(fvs)), float(lam)))
            best_lam = min(scores)[1]
        else:
            best_lam = 10.0
        fit = M.fit_bilinear_cvx(Z1_tr, Z2_tr, y_tr, lam_add=best_lam, mode=mode)
        eta_ev = M.predict_bilinear_eta(fit, Z1_ev, Z2_ev)
        eta_tr = M.predict_bilinear_eta(fit, Z1_tr, Z2_tr)
        rec: dict[str, Any] = {
            "selected_lam": best_lam, "metrics": _metrics_from_eta(eta_ev, y_ev),
            "train_nll": _metrics_from_eta(eta_tr, y_tr)["nll"],
            "success": fit["success"], "max_grad": fit["max_grad"],
            "w_frob": fit["w_frob"], "w_nuc": fit["w_nuc"], "eff_rank_sv": fit["eff_rank_sv"],
            "train_s": float(time.time() - t_m),
        }
        if do_emap and name == "BILIN_FULL_CVX":
            d1 = M.emap_exact_bilinear_params(fit, Z1_ev, Z2_ev, Z1_ev, Z2_ev)
            d2 = M.emap_exact_bilinear_params(fit, Z1_ev, Z2_ev, Z1_tr, Z2_tr)
            rec["L_D1"] = float(_metrics_from_eta(d1, y_ev)["nll"] - rec["metrics"]["nll"])
            rec["L_D2"] = float(_metrics_from_eta(d2, y_ev)["nll"] - rec["metrics"]["nll"])
        np.savez(ckpt_dir / f"{name}.npz", b=fit["b"], w1=fit["w1"], w2=fit["w2"], W=fit["W"], eta_ev=eta_ev)
        models_out[name] = rec

    # 3. BILIN_SEP_CVX (separate lam_add, lam_int)
    t_m = time.time()
    if elig:
        scores = []
        for la in c.BILIN_SEP_ADD_GRID:
            for li in c.BILIN_SEP_INT_GRID:
                fvs = []
                for fd in elig:
                    fit = M.fit_bilinear_cvx(fd["Z1_train"], fd["Z2_train"], fd["y_train"], lam_add=la, lam_int=li, mode="bilinear")
                    fvs.append(_metrics_from_eta(M.predict_bilinear_eta(fit, fd["Z1_val"], fd["Z2_val"]), fd["y_val"])["nll"])
                scores.append((float(np.mean(fvs)), float(la), float(li)))
        _, best_la, best_li = min(scores)
    else:
        best_la, best_li = 10.0, 10.0
    fit_s = M.fit_bilinear_cvx(Z1_tr, Z2_tr, y_tr, lam_add=best_la, lam_int=best_li, mode="bilinear")
    eta_ev = M.predict_bilinear_eta(fit_s, Z1_ev, Z2_ev)
    rec = {
        "selected_lam_add": best_la, "selected_lam_int": best_li,
        "metrics": _metrics_from_eta(eta_ev, y_ev),
        "train_nll": _metrics_from_eta(M.predict_bilinear_eta(fit_s, Z1_tr, Z2_tr), y_tr)["nll"],
        "w_frob": fit_s["w_frob"], "w_nuc": fit_s["w_nuc"], "eff_rank_sv": fit_s["eff_rank_sv"],
        "max_grad": fit_s["max_grad"], "train_s": float(time.time() - t_m),
    }
    if do_emap:
        d1 = M.emap_exact_bilinear_params(fit_s, Z1_ev, Z2_ev, Z1_ev, Z2_ev)
        d2 = M.emap_exact_bilinear_params(fit_s, Z1_ev, Z2_ev, Z1_tr, Z2_tr)
        rec["L_D1"] = float(_metrics_from_eta(d1, y_ev)["nll"] - rec["metrics"]["nll"])
        rec["L_D2"] = float(_metrics_from_eta(d2, y_ev)["nll"] - rec["metrics"]["nll"])
    np.savez(ckpt_dir / "BILIN_SEP_CVX.npz", b=fit_s["b"], w1=fit_s["w1"], w2=fit_s["w2"], W=fit_s["W"], eta_ev=eta_ev)
    models_out["BILIN_SEP_CVX"] = rec

    # 4. BILIN_GRAD (exact same objective as BILIN_FULL_CVX, Adam in float64)
    t_m = time.time()
    lam_g = float(models_out["BILIN_FULL_CVX"]["selected_lam"])
    if elig:
        feps = []
        for fd in elig:
            fg = M.fit_bilinear_grad_matched(fd["Z1_train"], fd["Z2_train"], fd["y_train"], lam=lam_g,
                                             V1=fd["Z1_val"], V2=fd["Z2_val"], vy=fd["y_val"],
                                             init_seed=42, lr=3e-2, max_epochs=400, patience=40, device=device)
            feps.append(fg["best_epoch"])
        sel_ep_g = max(1, int(round(float(np.mean(feps)))))
    else:
        sel_ep_g = 100
    fg = M.fit_bilinear_grad_matched(Z1_tr, Z2_tr, y_tr, lam=lam_g, init_seed=42, lr=3e-2,
                                     max_epochs=sel_ep_g, device=device)
    eta_ev = M.predict_bilinear_eta(fg, Z1_ev, Z2_ev)
    rec = {
        "selected_lam": lam_g, "selected_epochs": sel_ep_g,
        "metrics": _metrics_from_eta(eta_ev, y_ev),
        "train_nll": _metrics_from_eta(M.predict_bilinear_eta(fg, Z1_tr, Z2_tr), y_tr)["nll"],
        "obj": fg["obj"], "w_frob": fg["w_frob"], "w_nuc": fg["w_nuc"], "eff_rank_sv": fg["eff_rank_sv"],
        "train_s": float(time.time() - t_m),
    }
    if do_emap:
        d1 = M.emap_exact_bilinear_params(fg, Z1_ev, Z2_ev, Z1_ev, Z2_ev)
        d2 = M.emap_exact_bilinear_params(fg, Z1_ev, Z2_ev, Z1_tr, Z2_tr)
        rec["L_D1"] = float(_metrics_from_eta(d1, y_ev)["nll"] - rec["metrics"]["nll"])
        rec["L_D2"] = float(_metrics_from_eta(d2, y_ev)["nll"] - rec["metrics"]["nll"])
    np.savez(ckpt_dir / "BILIN_GRAD.npz", b=fg["b"], w1=fg["w1"], w2=fg["w2"], W=fg["W"], eta_ev=eta_ev)
    models_out["BILIN_GRAD"] = rec

    # 5. Rank-constrained & full-rank factorized bilinear (factor-norm = nuclear norm)
    for rank, name in [(2, "BILIN_RANK_2"), (4, "BILIN_RANK_4"), (8, "BILIN_RANK_8"),
                       (16, "BILIN_RANK_16"), (32, "BILIN_FULL_FAC")]:
        t_m = time.time()
        if elig:
            best_v, best_lam, best_ep = float("inf"), 1.0, 100
            for lam in c.FACTOR_LAM_GRID:
                fvs, feps = [], []
                for fd in elig:
                    ff = M.fit_factorized_bilinear(fd["Z1_train"], fd["Z2_train"], fd["y_train"], rank=rank, lam=lam,
                                                   V1=fd["Z1_val"], V2=fd["Z2_val"], vy=fd["y_val"],
                                                   init_seed=42, lr=3e-2, max_epochs=300, patience=30, device=device)
                    fvs.append(ff["best_val_nll"]); feps.append(ff["best_epoch"])
                mv = float(np.mean(fvs))
                if mv < best_v - 1e-12:
                    best_v, best_lam, best_ep = mv, float(lam), max(1, int(round(float(np.mean(feps)))))
        else:
            best_lam, best_ep = 1.0, 80
        inits = []
        d1_list, d2_list = [], []
        for iseed in c.INIT_SEEDS:
            ff = M.fit_factorized_bilinear(Z1_tr, Z2_tr, y_tr, rank=rank, lam=best_lam,
                                           init_seed=iseed, lr=3e-2, max_epochs=best_ep, device=device)
            eta_ev = M.predict_bilinear_eta(ff, Z1_ev, Z2_ev)
            m_ev = _metrics_from_eta(eta_ev, y_ev)
            m_tr = _metrics_from_eta(M.predict_bilinear_eta(ff, Z1_tr, Z2_tr), y_tr)
            row = {"init_seed": iseed, "metrics": m_ev, "train_nll": m_tr["nll"],
                   "w_frob": ff["w_frob"], "w_nuc": ff["w_nuc"], "eff_rank_sv": ff["eff_rank_sv"]}
            if do_emap and name in ("BILIN_RANK_8", "BILIN_FULL_FAC"):
                d1 = M.emap_exact_bilinear_params(ff, Z1_ev, Z2_ev, Z1_ev, Z2_ev)
                d2 = M.emap_exact_bilinear_params(ff, Z1_ev, Z2_ev, Z1_tr, Z2_tr)
                row["L_D1"] = float(_metrics_from_eta(d1, y_ev)["nll"] - m_ev["nll"])
                row["L_D2"] = float(_metrics_from_eta(d2, y_ev)["nll"] - m_ev["nll"])
            inits.append(row)
        models_out[name] = {
            "rank": rank, "selected_lam": best_lam, "selected_epochs": best_ep,
            "inits": inits, "train_s": float(time.time() - t_m),
        }

    # 6. Expressive matched-encoder neural models (3 init seeds)
    neural_archs = ["NL_ADD", "CONCAT", "RES", "LRTF", "MIF"]
    if B in c.REP_DIAG_BUDGETS:
        neural_archs.append("MIF_FIXED_ENC")
    for arch in neural_archs:
        t_m = time.time()
        freeze = arch == "MIF_FIXED_ENC"
        if elig:
            best_v, best_hp, best_ep = float("inf"), (1e-3, 1e-4), 15
            for lr, wd in c.NEURAL_HP_GRID:
                fvs, feps = [], []
                for fd in elig:
                    r = _train_neural(arch, fd["Z1_train"], fd["Z2_train"], fd["y_train"], lr, wd, 42,
                                      epochs=0, V1=fd["Z1_val"], V2=fd["Z2_val"], vy=fd["y_val"],
                                      max_epochs=200, patience=30, batch_size=256,
                                      device=device, freeze_encoders=freeze)
                    fvs.append(r["best_val_nll"]); feps.append(r["best_epoch"])
                mv = float(np.mean(fvs))
                if mv < best_v - 1e-12:
                    best_v, best_hp, best_ep = mv, (float(lr), float(wd)), max(1, int(round(float(np.mean(feps)))))
        else:
            best_hp, best_ep = (1e-3, 1e-4), 15
        inits = []
        for iseed in c.INIT_SEEDS:
            r = _train_neural(arch, Z1_tr, Z2_tr, y_tr, best_hp[0], best_hp[1], iseed,
                              epochs=best_ep, device=device, freeze_encoders=freeze)
            eta_ev = _eval_neural(r["model"], Z1_ev, Z2_ev, device)
            eta_tr = _eval_neural(r["model"], Z1_tr, Z2_tr, device)
            m_ev = _metrics_from_eta(eta_ev, y_ev)
            m_tr = _metrics_from_eta(eta_tr, y_tr)
            row = {"init_seed": iseed, "metrics": m_ev, "train_nll": m_tr["nll"],
                   "first_train_loss": r["first_train_loss"], "final_train_loss": r["final_train_loss"]}
            if do_emap and arch in ("CONCAT", "RES", "LRTF", "MIF"):
                d1 = M.emap_exact_torch(r["model"], Z1_ev, Z2_ev, Z1_ev, Z2_ev, device)
                d2 = M.emap_exact_torch(r["model"], Z1_ev, Z2_ev, Z1_tr, Z2_tr, device)
                row["L_D1"] = float(_metrics_from_eta(d1, y_ev)["nll"] - m_ev["nll"])
                row["L_D2"] = float(_metrics_from_eta(d2, y_ev)["nll"] - m_ev["nll"])
            torch.save({"state_dict": {k: v.cpu() for k, v in r["model"].state_dict().items()},
                        "arch": arch, "hp": list(best_hp), "epochs": best_ep, "init_seed": iseed},
                       ckpt_dir / f"{arch}_init{iseed}.pt")
            inits.append(row)
        models_out[arch] = {
            "selected_lr": best_hp[0], "selected_wd": best_hp[1], "selected_epochs": best_ep,
            "freeze_encoders": freeze, "inits": inits, "train_s": float(time.time() - t_m),
        }

    result = {
        "schema_version": "paper_a_a2s7e_run_v1",
        "status": "complete",
        "seed": int(seed), "budget": int(B), "device": str(device),
        "ledger": data["ledger"],
        "pca_sha1": data["pca_sha1"], "pca_sha2": data["pca_sha2"],
        "outer_pairs_sha": data["outer_pairs_sha"],
        "models": models_out,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(out_path, result)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", default="256,512,1024,2048,4096,8192")
    ap.add_argument("--shard", default="")
    args = ap.parse_args()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    stage = c.stage()
    budgets = [int(b.strip()) for b in args.budgets.split(",") if b.strip()]
    jobs = [(seed, B) for B in budgets for seed in c.COMM_SEEDS]
    shard = None
    if args.shard.strip():
        a_, b_ = args.shard.strip().split("/")
        shard = (int(a_), int(b_))
    t0 = time.time()
    n = 0
    for idx, (seed, B) in enumerate(jobs):
        if shard is not None and (idx % shard[1]) != shard[0]:
            continue
        r = run_case(seed, B, stage, device)
        n += 1
        print(json.dumps({"idx": idx, "seed": seed, "B": B, "elapsed_s": r["elapsed_s"]}), flush=True)
    print(json.dumps({"status": "a2s7e_shard_complete", "shard": args.shard, "device": str(device), "n_cases": n, "elapsed_s": time.time() - t0}))


if __name__ == "__main__":
    main()
