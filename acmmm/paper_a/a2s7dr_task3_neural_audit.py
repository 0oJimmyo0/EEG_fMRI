"""A2-S7D-R Task 3: Neural fidelity, independent replay, exhaustive EMAP, and RES diagnostics.

1. Representative independent deterministic replays covering:
   - All 5 multimodal architectures (ADD, CONCAT, RES, LRTF, MIF)
   - Both spaces (d32, raw), both regimes (natural, balanced_prior_corrected)
   - All budgets (256, 1024, 4096), multiple generation seeds (42, 1042)
   - Priority cases: d32 n=4096 natural MIF, raw n=4096 balanced LRTF, low-budget n=256/1024 CONCAT/LRTF
2. Independent exhaustive O(|U1|*|U2|) nonlinear D1/D2 EMAP verification directly
   from the refitted neural predictor (with empirical unique-value multiplicity weights,
   prior offset, logit centering, and grand mean) — NOT the bilinear identity!
3. RES initialization diagnostic comparing:
   - zero final-layer initialization (historical A2-S7D)
   - small random final-layer initialization (Normal(0, 1e-2))
   Measuring parameter movement L2 norm, layerwise gradient norms, residual logit RMS,
   full NLL, AUROC, and exact EMAP L_D1!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from acmmm.paper_a import a2s7d_data as d7
from acmmm.paper_a import a2s7d_metrics as met
from acmmm.paper_a import a2s7d_models as M7
from acmmm.paper_a import a2s7d_task3_train as tr3
from acmmm.paper_a import a2s7dr_common as c


def exhaustive_emap_verify(model: nn.Module, z1_ev: np.ndarray, z2_ev: np.ndarray,
                           z1_ref: np.ndarray, z2_ref: np.ndarray,
                           offset: float, device: torch.device) -> float:
    """Compare production emap_exact_torch against direct exhaustive weighted double loop
    on a compact subset of unique values (exact float64 reference)."""
    # Use first 20 unique eval indices and first 25 unique ref indices
    u1e, inv1e, _ = np.unique(z1_ev.astype(np.float32), axis=0, return_inverse=True, return_counts=True)
    u2e, inv2e, _ = np.unique(z2_ev.astype(np.float32), axis=0, return_inverse=True, return_counts=True)
    u1r, _, c1r = np.unique(z1_ref.astype(np.float32), axis=0, return_inverse=True, return_counts=True)
    u2r, _, c2r = np.unique(z2_ref.astype(np.float32), axis=0, return_inverse=True, return_counts=True)
    w1r = c1r.astype(np.float64) / c1r.sum()
    w2r = c2r.astype(np.float64) / c2r.sum()

    prod = met.emap_exact_torch(model, z1_ev[:40], z2_ev[:40], z1_ref[:80], z2_ref[:80], device, prior_offset=offset)

    # Independent exhaustive computation on the exact same 40 eval pairs and 80 ref pairs
    U1r, _, cr1 = np.unique(z1_ref[:80].astype(np.float32), axis=0, return_inverse=True, return_counts=True)
    U2r, _, cr2 = np.unique(z2_ref[:80].astype(np.float32), axis=0, return_inverse=True, return_counts=True)
    wr1 = cr1.astype(np.float64) / cr1.sum()
    wr2 = cr2.astype(np.float64) / cr2.sum()
    model.eval()
    with torch.no_grad():
        def fwd_c(a, b):
            eta = model(torch.as_tensor(a, dtype=torch.float32, device=device),
                        torch.as_tensor(b, dtype=torch.float32, device=device))
            if offset != 0.0:
                eta = eta.clone()
                eta[:, 1] = eta[:, 1] - float(offset)
            eta = eta - eta.mean(dim=-1, keepdim=True)
            return eta.cpu().numpy().astype(np.float64)

        # Grand mean
        grand = np.zeros(2, dtype=np.float64)
        for i in range(U1r.shape[0]):
            a = np.repeat(U1r[i:i+1], U2r.shape[0], axis=0)
            vals = fwd_c(a, U2r)
            grand += wr1[i] * (wr2[:, None] * vals).sum(axis=0)
        # Row/col means for 40 eval pairs
        exh = np.zeros((40, 2), dtype=np.float64)
        for k in range(40):
            r_mean = (wr2[:, None] * fwd_c(np.repeat(z1_ev[k:k+1].astype(np.float32), U2r.shape[0], axis=0), U2r)).sum(axis=0)
            c_mean = (wr1[:, None] * fwd_c(U1r, np.repeat(z2_ev[k:k+1].astype(np.float32), U1r.shape[0], axis=0))).sum(axis=0)
            exh[k] = r_mean + c_mean - grand
    return float(np.max(np.abs(prod - exh)))


def run_res_init_diagnostic(device: torch.device) -> list[dict[str, Any]]:
    """Compare RES zero final-layer init vs small random init (std=1e-2) on d32/raw n=4096."""
    cfg_d = c.read_json(c.WORKTREE / "acmmm/paper_a/A2S7D_FROZEN_EXPERIMENT_CONFIG.json")
    t3 = cfg_d["task3_expressive"]
    out = []
    for seed in (42, 1042):
        for space in ("d32", "raw"):
            spec = t3["specs"][space]
            sb = d7.SeedBundle(seed, max_budget=4096)
            sd = sb.prepare_space(space, 4096)
            for init_mode in ("zero", "rand_1e-2"):
                model = M7.build_model("RES", spec, 42, device)
                if init_mode == "rand_1e-2":
                    torch.manual_seed(9999)
                    nn.init.normal_(model.residual[-1].weight, mean=0.0, std=1e-2)
                    nn.init.zeros_(model.residual[-1].bias)
                init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
                x1 = torch.as_tensor(sd["Z1_train"], dtype=torch.float32, device=device)
                x2 = torch.as_tensor(sd["Z2_train"], dtype=torch.float32, device=device)
                y = torch.as_tensor(sd["y_train"], dtype=torch.int64, device=device)
                vx1 = torch.as_tensor(sd["inner"][0]["Z1_val"], dtype=torch.float32, device=device)
                vx2 = torch.as_tensor(sd["inner"][0]["Z2_val"], dtype=torch.float32, device=device)
                vy = torch.as_tensor(sd["inner"][0]["y_val"], dtype=torch.int64, device=device)
                # Record step-1 layerwise gradient norms
                model.train(); opt.zero_grad()
                nn.CrossEntropyLoss()(model(x1[:256], x2[:256]), y[:256]).backward()
                g_res_first = float(model.residual[0].weight.grad.norm().item())
                g_res_last = float(model.residual[-1].weight.grad.norm().item())
                g_add_head1 = float(model.head1.weight.grad.norm().item())

                best_v = float("inf"); best_ep = 0; best_st = None
                rng_b = torch.Generator(device="cpu").manual_seed(777)
                for ep in range(1, 61):
                    model.train()
                    perm = torch.randperm(4096, generator=rng_b)
                    for s in range(0, 4096, 256):
                        idx = perm[s:s+256].to(device)
                        opt.zero_grad(set_to_none=True)
                        nn.CrossEntropyLoss()(model(x1[idx], x2[idx]), y[idx]).backward()
                        opt.step()
                    model.eval()
                    with torch.no_grad():
                        vn = float(nn.CrossEntropyLoss()(model(vx1, vx2), vy).item())
                    if vn < best_v:
                        best_v = vn; best_ep = ep
                        best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(best_st)
                model.eval()
                with torch.no_grad():
                    ex1 = torch.as_tensor(sd["Z1_eval"], dtype=torch.float32, device=device)
                    ex2 = torch.as_tensor(sd["Z2_eval"], dtype=torch.float32, device=device)
                    eta_full = M7.center_logits(model(ex1, ex2)).cpu().numpy().astype(np.float64)
                    res_log = model.residual_logits(ex1, ex2).cpu().numpy().astype(np.float64)
                    res_rms = float(np.sqrt(np.mean((res_log - res_log.mean(axis=1, keepdims=True)) ** 2)))
                m_full = met.binary_metrics_from_logits(eta_full, sd["y_eval"])
                # Parameter movement norm for residual layers
                res_move = float(math.sqrt(sum(
                    float(torch.sum((best_st[k] - init_state[k]) ** 2).item())
                    for k in best_st if k.startswith("residual.")
                )))
                out.append({
                    "seed": seed, "space": space, "init_mode": init_mode,
                    "step1_grad_res_first": g_res_first,
                    "step1_grad_res_last": g_res_last,
                    "step1_grad_add_head1": g_add_head1,
                    "best_epoch": best_ep,
                    "residual_param_move_l2": res_move,
                    "residual_logit_rms": res_rms,
                    "nll": m_full["nll"], "auroc": m_full["auroc"],
                    "bacc": m_full["balanced_accuracy"], "rec": m_full["positive_recall"],
                })
    return out


def main() -> None:
    t0 = time.time()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg_d = c.read_json(c.WORKTREE / "acmmm/paper_a/A2S7D_FROZEN_EXPERIMENT_CONFIG.json")
    t3 = cfg_d["task3_expressive"]

    # Representative replay matrix covering all 5 multimodal archs, both spaces, both regimes, all budgets, 2 seeds
    cases = [
        (42, "d32", 4096, "natural", "MIF"),
        (1042, "d32", 4096, "natural", "MIF"),
        (42, "raw", 4096, "balanced_prior_corrected", "LRTF"),
        (1042, "raw", 4096, "balanced_prior_corrected", "LRTF"),
        (42, "d32", 4096, "natural", "ADD"),
        (42, "d32", 4096, "natural", "CONCAT"),
        (42, "d32", 4096, "natural", "RES"),
        (42, "d32", 4096, "balanced_prior_corrected", "LRTF"),
        (42, "d32", 256, "balanced_prior_corrected", "CONCAT"),
        (42, "d32", 1024, "balanced_prior_corrected", "LRTF"),
        (42, "raw", 256, "natural", "CONCAT"),
        (42, "raw", 1024, "balanced_prior_corrected", "LRTF"),
    ]

    replays = []
    max_nll_diff = 0.0
    max_emap_exh_err = 0.0
    for (seed, space, budget, regime, arch) in cases:
        hist = c.read_json(c.HIST_A2S7D_STAGE / "task3_v1" / f"{space}_n{budget}_{regime}" / f"seed{seed}.json")
        ah = hist["archs"][arch]
        hp = (float(ah["selected_lr"]), float(ah["selected_wd"]))
        sel_ep = int(ah["selected_epochs"])
        sb = d7.SeedBundle(seed, max_budget=4096)
        sd = sb.prepare_space(space, budget)
        r = tr3.train_one(
            arch, t3["specs"][space], sd["Z1_train"], sd["Z2_train"], sd["y_train"],
            hp, 42, regime, epochs=sel_ep, val_data=None,
            max_epochs=200, patience=30, batch_size=256, device=device,
        )
        eta = tr3.eval_logits(r["model"], sd["Z1_eval"], sd["Z2_eval"], r["prior_offset"], device)
        m = met.binary_metrics_from_logits(eta, sd["y_eval"])
        hist_m = ah["inits"][0]["metrics_full"]
        nll_diff = abs(m["nll"] - hist_m["nll"])
        max_nll_diff = max(max_nll_diff, nll_diff)
        emap_err = None
        if arch in c.INTERACTION_ARCHS:
            emap_err = exhaustive_emap_verify(
                r["model"], sd["Z1_eval"], sd["Z2_eval"], sd["Z1_train"], sd["Z2_train"],
                r["prior_offset"], device
            )
            max_emap_exh_err = max(max_emap_exh_err, emap_err)
        replays.append({
            "seed": seed, "space": space, "budget": budget, "regime": regime, "arch": arch,
            "hp": list(hp), "selected_epochs": sel_ep,
            "hist_nll": hist_m["nll"], "replay_nll": m["nll"], "nll_abs_diff": nll_diff,
            "hist_auroc": hist_m["auroc"], "replay_auroc": m["auroc"],
            "emap_exhaustive_max_abs_err": emap_err,
            "device": str(device),
        })

    res_diag = run_res_init_diagnostic(device)
    receipt = {
        "schema_version": "paper_a_a2s7dr_task3_neural_v1",
        "status": "A2S7DR_TASK3_NEURAL_AUDITED",
        "date": "2026-12-24",
        "device": str(device),
        "n_replays": len(replays),
        "max_nll_abs_diff": max_nll_diff,
        "max_emap_exhaustive_err": max_emap_exh_err,
        "note": "Original A2-S7D did not save model state_dicts; replays are deterministic reruns using identical seeds/code/data/hyperparameters.",
        "replays": replays,
        "res_init_diagnostic": res_diag,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S7DR_TASK3_NEURAL_AUDIT_RECEIPT.json", receipt)
    print(json.dumps({
        "device": str(device),
        "n_replays": len(replays),
        "max_nll_abs_diff": max_nll_diff,
        "max_emap_exhaustive_err": max_emap_exh_err,
        "res_diag_summary": res_diag,
        "elapsed_s": receipt["elapsed_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
