"""A2-S7E Gate 1: Outcome-blind strict-budget qualification, synthetic controls, and freeze."""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import torch

from acmmm.paper_a import a2s7e_common as c
from acmmm.paper_a import a2s7e_models as M
from acmmm.paper_a import a2s7e_strict_data as sd


def qualify_pools() -> dict[str, Any]:
    rows = []
    for seed in c.COMM_SEEDS:
        sp = sd.StrictSeedPool(seed, max_budget=max(c.BUDGETS))
        for B in c.BUDGETS:
            data = sp.prepare_strict_budget(B, c.DIM)
            led = data["ledger"]
            assert led["strict_budget_satisfied"], f"seed {seed} B={B} violated strict budget!"
            assert led["unique_pairs_union_all_roles"] <= B
            rows.append(led)
    # Summary by budget B
    by_b = {}
    for B in c.BUDGETS:
        rs = [r for r in rows if r["budget_B"] == B]
        by_b[str(B)] = {
            "n_seeds": len(rs),
            "mean_unique_pairs_union": float(np.mean([r["unique_pairs_union_all_roles"] for r in rs])),
            "mean_unique_images": float(np.mean([r["unique_images_total"] for r in rs])),
            "mean_n_pos_outer": float(np.mean([r["n_pos_outer"] for r in rs])),
            "mean_prevalence": float(np.mean([r["prevalence_outer"] for r in rs])),
            "mean_eligible_folds": float(np.mean([r["n_eligible_inner_folds"] for r in rs])),
            "min_eligible_folds": int(min(r["n_eligible_inner_folds"] for r in rs)),
            "mean_crossing_per_fold": float(np.mean([np.mean(r["crossing_edges_by_fold"]) for r in rs])),
            "mean_inner_train": float(np.mean([np.mean(r["inner_train_counts"]) for r in rs])),
            "mean_inner_val": float(np.mean([np.mean(r["inner_val_counts"]) for r in rs])),
            "mean_degree": float(np.mean([r["source_degree_mean"] for r in rs])),
            "max_degree": int(max(r["source_degree_max"] for r in rs)),
            "all_strict_le_B": all(r["strict_budget_satisfied"] for r in rs),
        }
    return {"n_total_pool_rows": len(rows), "summary_by_budget": by_b, "rows": rows}


def qualify_model_controls() -> dict[str, Any]:
    rng = np.random.default_rng(2026)
    z1 = rng.standard_normal((120, 6))
    z2 = rng.standard_normal((120, 6))
    y = ((z1[:, 0] * z2[:, 0]) > 0).astype(np.int64)

    # 1. Convex vs un-factorized gradient control objective parity
    f_cvx = M.fit_bilinear_cvx(z1, z2, y, lam_add=10.0, mode="bilinear")
    f_grd = M.fit_bilinear_grad_matched(z1, z2, y, lam=10.0, lr=5e-2, max_epochs=800)
    obj_gap = abs(f_cvx["obj"] - f_grd["obj"])
    w_diff = float(np.max(np.abs(f_cvx["W"] - f_grd["W"])))
    assert obj_gap < 1e-3, f"cvx vs grad objective mismatch: {obj_gap}"

    # 2. Factorized full-rank vs rank-constrained sanity
    f_r2 = M.fit_factorized_bilinear(z1, z2, y, rank=2, lam=1.0, lr=5e-2, max_epochs=300)
    assert np.linalg.matrix_rank(f_r2["W"], tol=1e-6) <= 2

    # 3. Exact bilinear EMAP parity vs brute-force double loop
    z1s, z2s = z1[:10], z2[:10]
    grid = np.array([[M.predict_bilinear_eta(f_cvx, z1s[i:i+1], z2s[j:j+1])[0, 1]
                      for j in range(10)] for i in range(10)])
    brute = np.array([grid[i].mean() + grid[:, j].mean() - grid.mean() for i in range(10) for j in range(10)])
    closed = M.emap_exact_bilinear_params(f_cvx, np.repeat(z1s, 10, axis=0), np.tile(z2s, (10, 1)), z1s, z2s)[:, 1]
    emap_err = float(np.max(np.abs(brute - closed)))
    assert emap_err <= 1e-12

    # 4. Neural parameter registration & frozen-encoder isolation
    dev = torch.device("cpu")
    fixed = M.NeuralFusion("MIF_FIXED_ENC", d=32, freeze_encoders=True, device=dev)
    assert all(not p.requires_grad for p in fixed.enc1.parameters())
    assert all(not p.requires_grad for p in fixed.enc2.parameters())
    assert any(p.requires_grad for p in fixed.fusion.parameters())

    return {
        "cvx_vs_grad_obj_gap": obj_gap,
        "cvx_vs_grad_max_W_diff": w_diff,
        "factorized_r2_matrix_rank": int(np.linalg.matrix_rank(f_r2["W"], tol=1e-6)),
        "bilinear_emap_err": emap_err,
        "fixed_encoder_verified": True,
    }


def main() -> None:
    t0 = time.time()
    pool_qual = qualify_pools()
    model_ctrl = qualify_model_controls()

    cfg = {
        "campaign": "A2-S7E Strict-Budget Interaction Learning and Mechanism Study",
        "branch": c.BRANCH,
        "starting_head": c.START_HEAD,
        "date": "2026-12-24",
        "stage": str(c.STAGE_DEFAULT),
        "official_reference_pins": {k: v["commit"] for k, v in c.OFFICIAL_REFS.items()},
        "resource_caps": c.RESOURCE_CAPS,
        "generation_seeds": list(c.COMM_SEEDS),
        "strict_budgets": list(c.BUDGETS),
        "dim": c.DIM,
        "inner_folds": c.INNER_FOLDS,
        "min_fold_pos": c.MIN_FOLD_POS,
        "crossing_edge_rule": "exclude any pair with one endpoint in fold f and one outside from inner fold f train & val; retain for outer refit on all B pairs",
        "sparse_fold_fallback": "if 0 inner folds eligible, use fixed middle regularization (lam=10.0, lr=1e-3, wd=1e-4, epochs=15)",
        "init_seeds": list(c.INIT_SEEDS),
        "emap_budgets_prespecified": list(c.EMAP_BUDGETS),
        "rep_diag_budgets_prespecified": list(c.REP_DIAG_BUDGETS),
        "grids": {
            "bilin_lam_grid": list(c.BILIN_LAM_GRID),
            "bilin_sep_add_grid": list(c.BILIN_SEP_ADD_GRID),
            "bilin_sep_int_grid": list(c.BILIN_SEP_INT_GRID),
            "rank_values": list(c.RANK_VALUES),
            "factor_lam_grid": list(c.FACTOR_LAM_GRID),
            "neural_hp_grid": [list(x) for x in c.NEURAL_HP_GRID],
        },
        "regularization_distinction": "BILIN_FULL_CVX/BILIN_GRAD use Frobenius penalty (lam/2)(||w1||^2+||w2||^2+||W||_F^2); factorized models use factor-norm penalty (lam/2)(||w1||^2+||w2||^2+||U||_F^2+||V||_F^2), equivalent to nuclear norm lam*||W||_* at global optimum, NOT Frobenius.",
        "practical_margin_nats": c.PRACTICAL_MARGIN,
        "alpha": c.ALPHA,
    }
    c.write_json(c.config_path(), cfg)
    cfg_sha = c.sha_file(c.config_path())
    receipt = {
        "schema_version": "paper_a_a2s7e_gate1_v1",
        "status": "A2S7E_GATE1_QUALIFIED_AND_FROZEN",
        "all_checks_passed": True,
        "date": "2026-12-24",
        "frozen_config_sha256": cfg_sha,
        "pool_qualification": pool_qual["summary_by_budget"],
        "model_controls": model_ctrl,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S7E_GATE1_QUALIFICATION_RECEIPT.json", receipt)
    c.write_json(c.stage() / "supervision_ledger_v1.json", pool_qual)
    print(json.dumps({
        "status": receipt["status"],
        "frozen_config_sha256": cfg_sha,
        "summary_by_budget": pool_qual["summary_by_budget"],
        "model_controls": model_ctrl,
        "elapsed_s": receipt["elapsed_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
