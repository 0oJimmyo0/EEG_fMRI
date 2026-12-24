"""A2-S7F Gate 2: Strict-budget predictive calibration (zero eval labels used for fitting!).

Evaluates:
  - HIST_SUM_CVX (historical summed-loss full CVX)
  - MEAN_FULL_CVX (corrected mean-loss full CVX)
  - MIF (historical S7E expressive MIF — reusing exact saved checkpoints & recipes)

Calibrators (fit strictly on source-disjoint cross-fitted inner-fold OOF predictions!):
  1. ORIG:      uncalibrated raw logit
  2. TEMP:      positive temperature scaling z / T (T > 0)
  3. SHRINK:    prevalence-centered shrinkage b_prev + alpha * (z - b_prev), alpha in [0, 1]
  4. LOGISTIC:  2-param logistic recalibration a + b * z where identifiable;
                prospectively frozen fallback to SHRINK when unidentifiable.

Also runs mandatory positive controls:
  - Known logit mis-scaling (T_true = 3.0)
  - Correctly calibrated logits (T_true = 1.0)
  - Independent random labels (alpha* near 0)
  - Constant predictor (handled explicitly)
  - Monotone ranking invariance (|delta AUROC| <= 1e-12)
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F

from acmmm.paper_a import a2s7e_models as M7E
from acmmm.paper_a import a2s7e_strict_data as sd7e
from acmmm.paper_a import a2s7f_common as c


def run_calibration_positive_controls() -> dict[str, Any]:
    rng = np.random.default_rng(4242)
    z_true = rng.normal(0.0, 1.5, size=2000)
    y = rng.binomial(1, expit(z_true)).astype(np.int64)
    # 1. Mis-scaled by factor 3.0
    z_bad = z_true * 3.0
    T_hat = c.fit_temperature_scaler(z_bad, y)
    assert abs(T_hat - 3.0) < 0.3, f"temp control failed: {T_hat}"
    # 2. Already calibrated (T_true = 1.0)
    T_ok = c.fit_temperature_scaler(z_true, y)
    assert abs(T_ok - 1.0) < 0.15, f"cal control failed: {T_ok}"
    # 3. Independent random labels -> shrinkage alpha near 0
    y_ind = rng.binomial(1, 0.10, size=2000).astype(np.int64)
    b_p = math.log(0.10 / 0.90)
    a_ind = c.fit_prevalence_shrinkage(z_true, y_ind, b_p)
    assert a_ind < 0.10, f"independent shrinkage control failed: {a_ind}"
    # 4. Constant predictor handled cleanly
    cal_const = c.stable_logistic_calibration(np.full(200, -2.0), y[:200])
    assert cal_const["status"] == "CONSTANT_PREDICTOR" and not cal_const["converged"]
    # 5. Monotone ranking invariance
    auc0 = float(roc_auc_score(y, z_bad))
    auc_t = float(roc_auc_score(y, z_bad / T_hat))
    assert abs(auc0 - auc_t) <= 1e-12
    return {
        "passed": True,
        "temp_recovery_true3": T_hat,
        "temp_recovery_true1": T_ok,
        "shrinkage_independent_alpha": a_ind,
        "constant_status": cal_const["status"],
        "ranking_invariance_diff": abs(auc0 - auc_t),
    }


def _generate_mif_oof_logits(data: dict[str, Any], elig: list[dict[str, Any]],
                             lr: float, wd: float, epochs: int, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Train MIF on each eligible inner fold with S7E's exact selected recipe -> OOF logits."""
    oz_all, oy_all = [], []
    for fd in elig:
        torch.manual_seed(42)
        np.random.seed(42)
        mod = M7E.NeuralFusion("MIF", d=c.DIM, h=64, hf=128, lrtf_rank=16, lrtf_out=32, mif_out=16, device=device).to(device)
        tx1 = torch.as_tensor(fd["Z1_train"], dtype=torch.float32, device=device)
        tx2 = torch.as_tensor(fd["Z2_train"], dtype=torch.float32, device=device)
        ty = torch.as_tensor(fd["y_train"], dtype=torch.int64, device=device)
        opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=wd)
        rng_b = torch.Generator(device="cpu").manual_seed(42 + 777)
        n = int(ty.numel()); bs = min(256, n)
        for _ in range(int(epochs)):
            mod.train()
            pm = torch.randperm(n, generator=rng_b)
            for s in range(0, n, bs):
                idx = pm[s:s + bs].to(device)
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(mod(tx1[idx], tx2[idx]), ty[idx]).backward()
                opt.step()
        mod.eval()
        with torch.no_grad():
            eta = mod(torch.as_tensor(fd["Z1_val"], dtype=torch.float32, device=device),
                      torch.as_tensor(fd["Z2_val"], dtype=torch.float32, device=device)).cpu().numpy().astype(np.float64)
        oz_all.append(eta[:, 1] - eta[:, 0])
        oy_all.append(fd["y_val"])
    return np.concatenate(oz_all), np.concatenate(oy_all)


def main() -> None:
    t0 = time.time()
    ctrl = run_calibration_positive_controls()
    stage = c.stage()
    g1_dir = stage / "gate1_v1"
    g2_dir = stage / "gate2_v1"
    g2_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    records = []
    for B in c.BUDGETS:
        for seed in c.COMM_SEEDS:
            out_path = g2_dir / f"B{B}_seed{seed}.json"
            if out_path.is_file():
                cached = c.read_json(out_path)
                if cached.get("status") == "complete":
                    records.append(cached)
                    continue
            npz = np.load(g1_dir / f"B{B}_seed{seed}.npz")
            y_ev = npz["y_eval"]
            b_prev = float(npz["b_prev"][0])
            res_seed: dict[str, Any] = {"status": "complete", "budget": B, "seed": seed, "models": {}}

            # Linear/bilinear models from Gate 1 (OOF already saved!)
            for mname in ("HIST_SUM_CVX", "MEAN_FULL_CVX"):
                z_ev = npz[f"{mname}__z_ev"]
                oof_z = npz[f"{mname}__oof_z"]
                oof_y = npz[f"{mname}__oof_y"]
                T = c.fit_temperature_scaler(oof_z, oof_y)
                alpha = c.fit_prevalence_shrinkage(oof_z, oof_y, b_prev)
                z_lr, lr_mode, _ = c.apply_calibrator_logistic_with_fallback(oof_z, oof_y, z_ev, b_prev)
                res_seed["models"][mname] = {
                    "T": T, "alpha": alpha, "logistic_mode": lr_mode, "n_oof": int(oof_y.size),
                    "ORIG": c.metrics_from_raw_logit(z_ev, y_ev),
                    "TEMP": c.metrics_from_raw_logit(z_ev / T, y_ev),
                    "SHRINK": c.metrics_from_raw_logit(b_prev + alpha * (z_ev - b_prev), y_ev),
                    "LOGISTIC": c.metrics_from_raw_logit(z_lr, y_ev),
                }

            # MIF: reuse exact S7E outer checkpoints for z_ev (avg of 3 init logits) + inner OOF
            sp = sd7e.StrictSeedPool(seed, max_budget=max(c.BUDGETS))
            data = sp.prepare_strict_budget(B, c.DIM)
            elig = [f for f in data["inner"] if f["eligible"]]
            run_s7e = c.read_json(c.HIST_A2S7E_STAGE / f"runs_v1/B{B}/seed{seed}.json")["models"]["MIF"]
            lr_m, wd_m, ep_m = float(run_s7e["selected_lr"]), float(run_s7e["selected_wd"]), int(run_s7e["selected_epochs"])
            z_ev_inits = []
            for iseed in c.INIT_SEEDS:
                ck = torch.load(c.HIST_A2S7E_STAGE / f"checkpoints_v1/B{B}_seed{seed}/MIF_init{iseed}.pt",
                                map_location="cpu", weights_only=True)
                mod = M7E.NeuralFusion("MIF", d=c.DIM, h=64, hf=128, lrtf_rank=16, lrtf_out=32, mif_out=16, device=device).to(device)
                mod.load_state_dict(ck["state_dict"]); mod.eval()
                with torch.no_grad():
                    eta = mod(torch.as_tensor(data["Z1_eval"], dtype=torch.float32, device=device),
                              torch.as_tensor(data["Z2_eval"], dtype=torch.float32, device=device)).cpu().numpy().astype(np.float64)
                z_ev_inits.append(eta[:, 1] - eta[:, 0])
            z_ev_mif = np.mean(z_ev_inits, axis=0)
            oof_z_m, oof_y_m = _generate_mif_oof_logits(data, elig, lr_m, wd_m, ep_m, device)
            Tm = c.fit_temperature_scaler(oof_z_m, oof_y_m)
            am = c.fit_prevalence_shrinkage(oof_z_m, oof_y_m, b_prev)
            z_lr_m, lr_mode_m, _ = c.apply_calibrator_logistic_with_fallback(oof_z_m, oof_y_m, z_ev_mif, b_prev)
            res_seed["models"]["MIF"] = {
                "T": Tm, "alpha": am, "logistic_mode": lr_mode_m, "n_oof": int(oof_y_m.size),
                "ORIG": c.metrics_from_raw_logit(z_ev_mif, y_ev),
                "TEMP": c.metrics_from_raw_logit(z_ev_mif / Tm, y_ev),
                "SHRINK": c.metrics_from_raw_logit(b_prev + am * (z_ev_mif - b_prev), y_ev),
                "LOGISTIC": c.metrics_from_raw_logit(z_lr_m, y_ev),
            }
            c.write_json(out_path, res_seed)
            records.append(res_seed)

    # Summary table
    summary = []
    for B in c.BUDGETS:
        rs = [r for r in records if r["budget"] == B]
        for mname in ("HIST_SUM_CVX", "MEAN_FULL_CVX", "MIF"):
            row: dict[str, Any] = {"budget": B, "model": mname,
                                   "mean_T": float(np.mean([r["models"][mname]["T"] for r in rs])),
                                   "mean_alpha": float(np.mean([r["models"][mname]["alpha"] for r in rs]))}
            for cal in ("ORIG", "TEMP", "SHRINK", "LOGISTIC"):
                row[f"{cal}_nll"] = float(np.mean([r["models"][mname][cal]["nll"] for r in rs]))
                row[f"{cal}_auroc"] = float(np.mean([r["models"][mname][cal]["auroc"] for r in rs]))
            summary.append(row)

    receipt = {
        "schema_version": "paper_a_a2s7f_gate2_v1",
        "status": "A2S7F_GATE2_COMPLETE",
        "date": "2026-12-24",
        "device": str(device),
        "positive_controls": ctrl,
        "summary": summary,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S7F_GATE2_CALIB_RECEIPT.json", receipt)
    print(json.dumps({"status": receipt["status"], "controls": ctrl, "elapsed_s": receipt["elapsed_s"]}, indent=2))
    for r in summary:
        print(f"B={r['budget']:4d} {r['model']:13s} | T={r['mean_T']:.2f} a={r['mean_alpha']:.2f} | ORIG={r['ORIG_nll']:.4f} TEMP={r['TEMP_nll']:.4f} SHRK={r['SHRINK_nll']:.4f} LOGI={r['LOGISTIC_nll']:.4f} | AUC={r['ORIG_auroc']:.3f}")


if __name__ == "__main__":
    main()
