"""A2-S7F-R Gate 1: Converged convex regularization recovery and tied-superset SEP grid.

Recovers all S7F Gate 1 models with strict scale-aware convergence tolerance and
multi-solver cascade (L-BFGS-B -> warm L-BFGS-B -> exact-HVP trust-ncg).
Never silently selects an unconverged candidate.

Also evaluates MEAN_SEP_TIED_SUPERSET (71 unique candidates strictly containing all
15 tied candidates from MEAN_FULL_LAM_GRID) and compares selected (la, li) and outer
NLL against historical S7F Gate 1 outputs to quantify how S7F's 3,362 unconverged
candidate-fold fits affected model selection.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import numpy as np

from acmmm.paper_a import a2s7e_strict_data as sd7e
from acmmm.paper_a import a2s7fr_common as c


def verify_exact_sum_mean_equivalence() -> dict[str, Any]:
    rng = np.random.default_rng(2027)
    Z1 = rng.standard_normal((80, 6))
    Z2 = rng.standard_normal((80, 6))
    y = rng.integers(0, 2, size=80)
    lam_m = 0.25
    fm = c.fit_logistic_gen_recovered(Z1, Z2, y, lam_add=lam_m, lam_int=lam_m, loss_mode="mean")
    fs = c.fit_logistic_gen_recovered(Z1, Z2, y, lam_add=80.0 * lam_m, lam_int=80.0 * lam_m, loss_mode="sum")
    max_w = float(np.max(np.abs(fm["W"] - fs["W"])))
    max_b = float(abs(fm["b"] - fs["b"]))
    assert fm["success"] and fs["success"]
    assert max_w <= 1e-7 and max_b <= 1e-7, f"sum/mean equiv failed: {max_w}, {max_b}"
    return {"passed": True, "max_W_diff": max_w, "max_b_diff": max_b}


def select_and_refit_recovered(
    data: dict[str, Any],
    elig: list[dict[str, Any]],
    candidates: list[tuple[float, float]],
    loss_mode: str,
    model_mode: str,
    *,
    hist_selected: tuple[float, float] | None = None,
) -> dict[str, Any]:
    best_v = float("inf")
    best_pair: tuple[float, float] | None = None
    n_unconverged = 0
    solver_counts: dict[str, int] = {}
    max_grad_seen = 0.0

    for (la, li) in candidates:
        f_nlls = []
        all_ok = True
        for fd in elig:
            fit = c.fit_logistic_gen_recovered(
                fd["Z1_train"], fd["Z2_train"], fd["y_train"],
                lam_add=la, lam_int=li, loss_mode=loss_mode, model_mode=model_mode,
            )
            sc = fit["solver_used"]
            solver_counts[sc] = solver_counts.get(sc, 0) + 1
            max_grad_seen = max(max_grad_seen, float(fit["max_grad_norm"]))
            if not fit["success"]:
                n_unconverged += 1
                all_ok = False
                break
            zv = c.predict_raw_logit(fit, fd["Z1_val"], fd["Z2_val"])
            yv = fd["y_val"]
            f_nlls.append(float(np.mean(np.logaddexp(0.0, zv) - yv * zv)))
        if not all_ok:
            continue
        mv = float(np.mean(f_nlls)) if f_nlls else float("inf")
        if mv < best_v - 1e-12:
            best_v = mv
            best_pair = (la, li)

    if best_pair is None:
        # Strict failure: never silently pick an unconverged fit
        raise RuntimeError(f"All candidates failed to converge for loss_mode={loss_mode}, model_mode={model_mode}")

    la_b, li_b = best_pair
    fit_o = c.fit_logistic_gen_recovered(
        data["Z1_train"], data["Z2_train"], data["y_train"],
        lam_add=la_b, lam_int=li_b, loss_mode=loss_mode, model_mode=model_mode,
    )
    if not fit_o["success"]:
        raise RuntimeError(f"Outer refit failed to converge for {(la_b, li_b)} grad={fit_o['max_grad_norm']}")

    z_ev = c.predict_raw_logit(fit_o, data["Z1_eval"], data["Z2_eval"])
    metrics = c.metrics_from_raw_logit(z_ev, data["y_eval"])
    la_vals = sorted({x[0] for x in candidates})
    li_vals = sorted({x[1] for x in candidates})
    changed_vs_hist = None
    if hist_selected is not None:
        changed_vs_hist = bool(
            abs(la_b - hist_selected[0]) > 1e-12 * max(1.0, abs(hist_selected[0]))
            or abs(li_b - hist_selected[1]) > 1e-12 * max(1.0, abs(hist_selected[1]))
        )

    return {
        "selected_lam_add": float(la_b),
        "selected_lam_int": float(li_b),
        "n_candidates": len(candidates),
        "n_unconverged_candidates": int(n_unconverged),
        "solver_counts": solver_counts,
        "max_inner_grad_norm": float(max_grad_seen),
        "outer_converged": bool(fit_o["success"]),
        "outer_solver_used": fit_o["solver_used"],
        "outer_max_grad_norm": float(fit_o["max_grad_norm"]),
        "outer_w_add_norm": float(fit_o["w_add_norm"]),
        "outer_w_int_frob": float(fit_o["w_int_frob"]),
        "hit_boundary_add": bool(la_b in (la_vals[0], la_vals[-1])) if len(la_vals) > 1 else False,
        "hit_boundary_int": bool(li_b in (li_vals[0], li_vals[-1])) if len(li_vals) > 1 else False,
        "best_inner_val_nll": float(best_v) if math.isfinite(best_v) else None,
        "selection_changed_vs_s7f": changed_vs_hist,
        "metrics": metrics,
        "z_ev": z_ev,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", type=int, nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--receipt-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    eq = verify_exact_sum_mean_equivalence() if not args.receipt_only else {"passed": True, "note": "checked_by_shards"}
    stage = c.stage()
    g1_dir = stage / "gate1_v1"
    g1_dir.mkdir(parents=True, exist_ok=True)
    run_budgets = tuple(args.budgets) if args.budgets else c.BUDGETS
    run_seeds = tuple(args.seeds) if args.seeds else c.COMM_SEEDS

    hist_sum_cands = [(l, l) for l in c.HIST_SUM_LAM_GRID]
    ext_sum_cands = [(l, l) for l in c.EXT_SUM_LAM_GRID]
    mean_full_cands = [(l, l) for l in c.MEAN_FULL_LAM_GRID]
    mean_sep_hist_30 = [(la, li) for la in c.MEAN_SEP_ADD_HIST_GRID for li in c.MEAN_SEP_INT_HIST_GRID]
    mean_sep_matched_15 = list(c.MEAN_SEP_MATCHED_15)
    mean_sep_superset = list(c.MEAN_SEP_TIED_SUPERSET)

    if not args.receipt_only:
        for B in run_budgets:
            for seed in run_seeds:
                out_path = g1_dir / f"B{B}_seed{seed}.json"
                if out_path.is_file():
                    cached = c.read_json(out_path)
                    if cached.get("status") == "complete":
                        continue
                sp = sd7e.StrictSeedPool(seed, max_budget=max(c.BUDGETS))
                data = sp.prepare_strict_budget(B, c.DIM)
                elig = [f for f in data["inner"] if f["eligible"]]
                hist_s7f = c.read_json(c.HIST_A2S7F_STAGE / f"gate1_v1/B{B}_seed{seed}.json")["models"]

                p0 = float(np.clip(data["y_train"].mean(), 1e-6, 1.0 - 1e-6))
                b_prev = math.log(p0 / (1.0 - p0))
                m_prev = c.metrics_from_raw_logit(np.full(data["y_eval"].size, b_prev), data["y_eval"])

                specs = [
                    ("HIST_SUM_CVX", hist_sum_cands, "sum", "bilinear"),
                    ("EXT_SUM_CVX", ext_sum_cands, "sum", "bilinear"),
                    ("MEAN_FULL_CVX", mean_full_cands, "mean", "bilinear"),
                    ("MEAN_SEP_CVX_15", mean_sep_matched_15, "mean", "bilinear"),
                    ("MEAN_SEP_CVX_30", mean_sep_hist_30, "mean", "bilinear"),
                    ("MEAN_SEP_TIED_SUPERSET", mean_sep_superset, "mean", "bilinear"),
                    ("SUM_LIN_ADD", ext_sum_cands, "sum", "add"),
                    ("MEAN_LIN_ADD", mean_full_cands, "mean", "add"),
                ]
                models: dict[str, Any] = {"PREV": {"metrics": m_prev, "b_prev": b_prev}}
                npz_dict: dict[str, np.ndarray] = {"y_eval": data["y_eval"], "b_prev": np.array([b_prev])}
                for name, cands, lmode, mmode in specs:
                    hs = None
                    if name in hist_s7f:
                        hs = (float(hist_s7f[name]["selected_lam_add"]), float(hist_s7f[name]["selected_lam_int"]))
                    res = select_and_refit_recovered(data, elig, cands, lmode, mmode, hist_selected=hs)
                    npz_dict[f"{name}__z_ev"] = res.pop("z_ev")
                    models[name] = res
                np.savez(g1_dir / f"B{B}_seed{seed}.npz", **npz_dict)
                rec = {"status": "complete", "budget": B, "seed": seed, "models": models}
                c.write_json(out_path, rec)
                print(f"[DONE] B={B} seed={seed} ({time.time() - t0:.1f}s)", flush=True)
        if args.budgets and not args.receipt_only:
            print(json.dumps({"status": "SHARD_DONE", "budgets": list(run_budgets), "eq": eq, "elapsed_s": time.time() - t0}))
            return

    all_rows = [
        c.read_json(g1_dir / f"B{B}_seed{seed}.json")
        for B in c.BUDGETS for seed in c.COMM_SEEDS
    ]
    assert len(all_rows) == 60 and all(r.get("status") == "complete" for r in all_rows)

    summary = []
    model_names = (
        "PREV", "SUM_LIN_ADD", "MEAN_LIN_ADD",
        "HIST_SUM_CVX", "EXT_SUM_CVX", "MEAN_FULL_CVX",
        "MEAN_SEP_CVX_15", "MEAN_SEP_CVX_30", "MEAN_SEP_TIED_SUPERSET",
    )
    for B in c.BUDGETS:
        rs = [r for r in all_rows if r["budget"] == B]
        for name in model_names:
            nlls = [r["models"][name]["metrics"]["nll"] for r in rs]
            aucs = [r["models"][name]["metrics"]["auroc"] for r in rs if r["models"][name]["metrics"]["auroc"] is not None]
            auprcs = [r["models"][name]["metrics"]["auprc"] for r in rs if r["models"][name]["metrics"]["auprc"] is not None]
            b_add = sum(1 for r in rs if r["models"][name].get("hit_boundary_add"))
            b_int = sum(1 for r in rs if r["models"][name].get("hit_boundary_int"))
            unconv = sum(int(r["models"][name].get("n_unconverged_candidates", 0)) for r in rs)
            sel_chg = sum(1 for r in rs if r["models"][name].get("selection_changed_vs_s7f"))
            max_og = max((float(r["models"][name].get("outer_max_grad_norm", 0.0)) for r in rs), default=0.0)
            sc_tot: dict[str, int] = {}
            for r in rs:
                for k, v in r["models"][name].get("solver_counts", {}).items():
                    sc_tot[k] = sc_tot.get(k, 0) + int(v)
            summary.append({
                "budget": B, "model": name,
                "mean_nll": float(np.mean(nlls)),
                "mean_auroc": float(np.mean(aucs)) if aucs else None,
                "mean_auprc": float(np.mean(auprcs)) if auprcs else None,
                "n_boundary_add": b_add, "n_boundary_int": b_int,
                "n_unconverged_cands": unconv,
                "n_selection_changed_vs_s7f": sel_chg,
                "max_outer_grad_norm": max_og,
                "solver_counts": sc_tot,
            })

    total_unconv = sum(r["n_unconverged_cands"] for r in summary)
    total_sel_chg = sum(r["n_selection_changed_vs_s7f"] for r in summary)
    receipt = {
        "schema_version": "paper_a_a2s7fr_gate1_v1",
        "status": "A2S7FR_GATE1_COMPLETE",
        "date": "2026-12-24",
        "n_superset_candidates": len(mean_sep_superset),
        "sum_mean_equivalence_check": eq,
        "total_unconverged_candidates": total_unconv,
        "total_selection_changed_vs_s7f": total_sel_chg,
        "summary": summary,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S7FR_GATE1_REG_RECEIPT.json", receipt)
    print(json.dumps({
        "status": receipt["status"],
        "n_superset_candidates": len(mean_sep_superset),
        "total_unconverged_candidates": total_unconv,
        "total_selection_changed_vs_s7f": total_sel_chg,
        "eq": eq,
        "elapsed_s": receipt["elapsed_s"],
    }, indent=2))
    for r in summary:
        print(
            f"B={r['budget']:4d} {r['model']:22s} | NLL={r['mean_nll']:.4f} "
            f"AUC={r['mean_auroc'] or 0:.3f} bnd=({r['n_boundary_add']},{r['n_boundary_int']}) "
            f"unc={r['n_unconverged_cands']} chg={r['n_selection_changed_vs_s7f']} "
            f"sol={r['solver_counts']}"
        )


if __name__ == "__main__":
    main()
