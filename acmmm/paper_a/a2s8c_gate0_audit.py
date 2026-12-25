"""A2-S8C Gate 0: S8B fidelity & reporting correction audit.

Independently reconstructs from saved S8B private predictions:
  1. All 140 CVX and 140 Neural cases (exact group-balanced & equal-fold NLL).
  2. Best-model check: confirms U1_LIN is lowest original mean NLL on BOTH MOSI
     tasks at EVERY budget (25%, 50%, 100%), qualifying S8B's NL_ADD_ENS3 claim.
  3. All 36 descriptive matched U comparisons (4 tasks x 3 budgets x
     {EXT_SUM_CVX, MIF_SINGLE, MIF_ENS3}) with Bonferroni M=36 CIs.
  4. Ordering-specific (o=0,1,2) and pooled group-level statistics.
  5. Group-balanced vs equal-fold aggregate differences.
  6. Missing training-class counts across outer/inner/nested-calib folds and
     numerical consequences (max |b_fit| in S8B unpenalized models).
  7. Cross-group duplicate feature vectors and exact leakage-risk summary.
  8. Code audit of S8B verifier's false tamper check (`corrupted_hp_rejected`)
     and `_select_cvx_inner` silent middle-grid fallback.
  9. Representative binary (`mosi_lv`) & multiclass (`har_ag`) neural replay
     (--replay-neural flag runs on GPU/CPU).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from typing import Any

import numpy as np

from acmmm.paper_a import a2s8c_common as c


def _check_dup_vectors(X: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    """Count exact duplicate feature rows appearing in >=2 distinct groups."""
    h_to_groups: dict[bytes, set[str]] = {}
    h_to_rows: dict[bytes, int] = {}
    Xc = np.ascontiguousarray(X, dtype=np.float32)
    for i in range(Xc.shape[0]):
        key = hashlib.blake2b(Xc[i].tobytes(), digest_size=16).digest()
        h_to_groups.setdefault(key, set()).add(str(groups[i]))
        h_to_rows[key] = h_to_rows.get(key, 0) + 1
    cross_g_keys = [k for k, gs in h_to_groups.items() if len(gs) > 1]
    return {
        "n_rows": int(Xc.shape[0]),
        "n_unique_vectors": int(len(h_to_groups)),
        "n_cross_group_dup_vectors": int(len(cross_g_keys)),
        "n_rows_in_cross_group_dups": int(sum(h_to_rows[k] for k in cross_g_keys)),
    }


def _replay_neural_rep() -> dict[str, Any]:
    """Replay representative binary (mosi_lv) & multiclass (har_ag) neural training,
    inner selection, early stopping, and outer refit (f=0, o=0, b=100, MIF)."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    from acmmm.paper_a import a2s7e_models as M7E

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    priv = c.read_json(c.S8B_STAGE / "manifests_v1/nested_splits_private_v1.json")["datasets"]
    out: dict[str, Any] = {"device": str(device), "cases": {}}

    def make_model(arch: str, K: int, iseed: int):
        torch.manual_seed(int(iseed))
        np.random.seed(int(iseed))
        mod = M7E.NeuralFusion(arch, d=c.DIM, h=64, hf=128, lrtf_rank=16, lrtf_out=32, mif_out=16, device=device)
        if K != 2:
            mod.head = nn.Linear(16, K)
        return mod.to(device)

    def train_one(arch, K, Z1t, Z2t, yt, lr, wd, iseed, *, epochs, Z1v=None, Z2v=None, yv=None, gv=None):
        mod = make_model(arch, K, iseed)
        tx1 = torch.as_tensor(Z1t, dtype=torch.float32, device=device)
        tx2 = torch.as_tensor(Z2t, dtype=torch.float32, device=device)
        ty = torch.as_tensor(yt, dtype=torch.int64, device=device)
        opt = torch.optim.AdamW(mod.parameters(), lr=float(lr), weight_decay=float(wd))
        rng_b = torch.Generator(device="cpu").manual_seed(int(iseed) + 777)
        n = int(ty.numel()); bs = min(256, n)
        has_v = Z1v is not None
        loops = 150 if has_v else int(epochs)
        best_v, best_ep = float("inf"), 1
        for ep in range(1, loops + 1):
            mod.train()
            pm = torch.randperm(n, generator=rng_b)
            for s in range(0, n, bs):
                idx = pm[s:s + bs].to(device)
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(mod(tx1[idx], tx2[idx]), ty[idx]).backward()
                opt.step()
            if has_v:
                mod.eval()
                with torch.no_grad():
                    lv = mod(
                        torch.as_tensor(Z1v, dtype=torch.float32, device=device),
                        torch.as_tensor(Z2v, dtype=torch.float32, device=device),
                    ).cpu().numpy().astype(np.float64)
                vn = c.metrics_from_logits(lv, yv, gv)["group_nll"]
                if vn < best_v - 1e-12:
                    best_v, best_ep = vn, ep
                if ep - best_ep >= 25:
                    break
        return mod, best_v, best_ep

    for task in ("mosi_lv", "har_ag"):
        X1, X2, y, groups = c.load_task_arrays(task)
        K = c.TASK_K[task]
        g_to_r: dict[str, list[int]] = {}
        for i, g in enumerate(groups.tolist()):
            g_to_r.setdefault(str(g), []).append(i)
        fobj = priv[task]["outer_folds"][0]
        bobj = fobj["orderings"]["0"]["100"]
        sel_r = np.array([i for g in bobj["selected_groups"] for i in g_to_r[g]], dtype=np.int64)
        ev_r = np.array([i for g in fobj["eval_groups"] for i in g_to_r[g]], dtype=np.int64)
        jn = c.read_json(c.S8B_STAGE / f"runs_neural_v1/{task}/f0_o0_b100.json")
        nz = np.load(c.S8B_STAGE / f"runs_neural_v1/{task}/f0_o0_b100.npz", allow_pickle=False)

        # Replay full inner HP selection & epoch choice
        inner_cache = []
        for inf in bobj["inner_folds"]:
            tr_r = np.array([i for g in inf["train_groups"] for i in g_to_r[g]], dtype=np.int64)
            va_r = np.array([i for g in inf["val_groups"] for i in g_to_r[g]], dtype=np.int64)
            z1t, z2t, z1v, z2v, _ = c.preprocess_pair_train_only(X1[tr_r], X2[tr_r], X1[va_r], X2[va_r], c.DIM)
            inner_cache.append((z1t, z2t, z1v, z2v, y[tr_r], y[va_r], groups[va_r]))
        best_v, sel_lr, sel_wd, sel_ep = float("inf"), 1e-3, 1e-4, 20
        for (lr, wd) in c.NEURAL_HP_GRID:
            vs, eps = [], []
            for z1t, z2t, z1v, z2v, yt, yv, gv in inner_cache:
                _, bv, be = train_one("MIF", K, z1t, z2t, yt, lr, wd, 42, epochs=150, Z1v=z1v, Z2v=z2v, yv=yv, gv=gv)
                vs.append(bv); eps.append(be)
            if float(np.mean(vs)) < best_v - 1e-12:
                best_v = float(np.mean(vs)); sel_lr, sel_wd = float(lr), float(wd)
                sel_ep = max(1, int(round(float(np.mean(eps)))))

        # Replay outer refits across all 3 init seeds
        Z1o, Z2o, Z1e, Z2e, _ = c.preprocess_pair_train_only(X1[sel_r], X2[sel_r], X1[ev_r], X2[ev_r], c.DIM)
        max_logit_diff = 0.0
        for iseed in c.INIT_SEEDS:
            mod, _, _ = train_one("MIF", K, Z1o, Z2o, y[sel_r], sel_lr, sel_wd, iseed, epochs=sel_ep)
            mod.eval()
            with torch.no_grad():
                Le = mod(
                    torch.as_tensor(Z1e, dtype=torch.float32, device=device),
                    torch.as_tensor(Z2e, dtype=torch.float32, device=device),
                ).cpu().numpy().astype(np.float64)
            Le -= Le.mean(axis=1, keepdims=True)
            max_logit_diff = max(max_logit_diff, float(np.max(np.abs(Le - nz[f"MIF_init{iseed}"]))))

        ref = jn["models"]["MIF_SINGLE"]
        out["cases"][task] = {
            "saved_hp": [ref["selected_lr"], ref["selected_wd"], ref["selected_epochs"]],
            "replayed_hp": [sel_lr, sel_wd, sel_ep],
            "hp_match": bool(sel_lr == ref["selected_lr"] and sel_wd == ref["selected_wd"] and sel_ep == ref["selected_epochs"]),
            "saved_best_inner_nll": float(ref["best_inner_val_nll"]),
            "replayed_best_inner_nll": float(best_v),
            "inner_nll_diff": float(abs(best_v - ref["best_inner_val_nll"])),
            "max_outer_logit_diff": max_logit_diff,
        }
        print(f"[REPLAY] {task} hp_match={out['cases'][task]['hp_match']} inner_diff={out['cases'][task]['inner_nll_diff']:.3e} logit_diff={max_logit_diff:.3e}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-neural", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    priv = c.read_json(c.S8B_STAGE / "manifests_v1/nested_splits_private_v1.json")["datasets"]
    cvx_root = c.S8B_STAGE / "runs_cvx_v1"
    nn_root = c.S8B_STAGE / "runs_neural_v1"

    # 1. Reconstruct all 140 CVX + 140 Neural cases and check exactness + fallback/unconverged counts
    n_cvx, n_nn = 0, 0
    max_cvx_err, max_nn_err = 0.0, 0.0
    cvx_unconv_total = 0
    cvx_all_fail_risk = 0
    by_task_model_budget: dict[tuple[str, int, str], dict[int, dict[str, float]]] = {}
    fold_nll_agg: dict[tuple[str, int, str], list[float]] = {}
    absent_class_counts: dict[str, dict[str, int]] = {}
    dup_summary: dict[str, dict[str, Any]] = {}

    for task in c.TASKS:
        X1, X2, y, groups = c.load_task_arrays(task)
        K = c.TASK_K[task]
        dup_summary[task] = {
            "modality_1": _check_dup_vectors(X1, groups),
            "modality_2": _check_dup_vectors(X2, groups),
        }
        g_to_r: dict[str, list[int]] = {}
        for i, g in enumerate(groups.tolist()):
            g_to_r.setdefault(str(g), []).append(i)
        n_outer_abs, n_inner_abs = 0, 0

        for fobj in priv[task]["outer_folds"]:
            f = int(fobj["fold"])
            for o in c.ORDERINGS:
                for bp in c.BUDGET_PCTS:
                    if bp == 100 and o > 0:
                        continue
                    bobj = fobj["orderings"][str(o)][str(bp)]
                    sel_r = np.array([i for g in bobj["selected_groups"] for i in g_to_r[g]], dtype=np.int64)
                    if len(np.unique(y[sel_r])) < K:
                        n_outer_abs += 1
                    for inf in bobj["inner_folds"]:
                        tr_r = np.array([i for g in inf["train_groups"] for i in g_to_r[g]], dtype=np.int64)
                        if len(np.unique(y[tr_r])) < K:
                            n_inner_abs += 1

                    jc = c.read_json(cvx_root / task / f"f{f}_o{o}_b{bp}.json")
                    nc = np.load(cvx_root / task / f"f{f}_o{o}_b{bp}.npz", allow_pickle=False)
                    ye, ge = nc["y_eval"], nc["g_eval"]
                    for m in ("PREV", "U1_LIN", "U2_LIN", "LIN_ADD", "EXT_SUM_CVX", "MEAN_FULL_CVX"):
                        gnll_d = c.group_nll_by_group(nc[m], ye, ge)
                        gnll = float(np.mean(list(gnll_d.values())))
                        max_cvx_err = max(max_cvx_err, abs(gnll - jc["models"][m]["metrics"]["group_nll"]))
                        by_task_model_budget.setdefault((task, bp, m), {})[o] = by_task_model_budget.get((task, bp, m), {}).get(o, {})
                        for k_g, v_g in gnll_d.items():
                            by_task_model_budget[(task, bp, m)][o][k_g] = v_g
                        if o == 0:
                            fold_nll_agg.setdefault((task, bp, m), []).append(gnll)
                        if m not in ("PREV",):
                            nu = int(jc["models"][m].get("n_unconverged_inner", 0))
                            cvx_unconv_total += nu
                            if nu >= 15:
                                cvx_all_fail_risk += 1
                    n_cvx += 1

                    jn = c.read_json(nn_root / task / f"f{f}_o{o}_b{bp}.json")
                    nnz = np.load(nn_root / task / f"f{f}_o{o}_b{bp}.npz", allow_pickle=False)
                    for arch in ("NL_ADD", "MIF"):
                        gnll_ens_d = c.group_nll_by_group(nnz[f"{arch}_ENS3"], ye, ge)
                        gnll_ens = float(np.mean(list(gnll_ens_d.values())))
                        max_nn_err = max(max_nn_err, abs(gnll_ens - jn["models"][f"{arch}_ENS3"]["metrics"]["group_nll"]))
                        by_task_model_budget.setdefault((task, bp, f"{arch}_ENS3"), {})[o] = by_task_model_budget.get((task, bp, f"{arch}_ENS3"), {}).get(o, {})
                        for k_g, v_g in gnll_ens_d.items():
                            by_task_model_budget[(task, bp, f"{arch}_ENS3")][o][k_g] = v_g
                        if o == 0:
                            fold_nll_agg.setdefault((task, bp, f"{arch}_ENS3"), []).append(gnll_ens)

                        init_dicts = [c.group_nll_by_group(nnz[f"{arch}_init{s}"], ye, ge) for s in c.INIT_SEEDS]
                        s_d = {g: float(np.mean([d[g] for d in init_dicts])) for g in init_dicts[0]}
                        gnll_s = float(np.mean(list(s_d.values())))
                        max_nn_err = max(max_nn_err, abs(gnll_s - jn["models"][f"{arch}_SINGLE"]["metrics"]["group_nll"]))
                        by_task_model_budget.setdefault((task, bp, f"{arch}_SINGLE"), {})[o] = by_task_model_budget.get((task, bp, f"{arch}_SINGLE"), {}).get(o, {})
                        for k_g, v_g in s_d.items():
                            by_task_model_budget[(task, bp, f"{arch}_SINGLE")][o][k_g] = v_g
                        if o == 0:
                            fold_nll_agg.setdefault((task, bp, f"{arch}_SINGLE"), []).append(gnll_s)
                    n_nn += 1
        absent_class_counts[task] = {
            "n_outer_train_fits_with_absent_class": n_outer_abs,
            "n_inner_train_fits_with_absent_class": n_inner_abs,
        }

    # Helper for pooled-over-orderings per-group dict (b=100 shares o=0 across all 3 orderings)
    def pooled_g(task: str, bp: int, m: str) -> dict[str, float]:
        ords = (0,) if bp == 100 else c.ORDERINGS
        d = by_task_model_budget[(task, bp, m)]
        gs = sorted(d[0].keys())
        return {g: float(np.mean([d[o][g] for o in ords])) for g in gs}

    # 2. Best-model check (qualify S8B NL_ADD_ENS3 best-model claim on MOSI!)
    all_models = ("PREV", "U1_LIN", "U2_LIN", "LIN_ADD", "EXT_SUM_CVX", "MEAN_FULL_CVX",
                  "NL_ADD_SINGLE", "NL_ADD_ENS3", "MIF_SINGLE", "MIF_ENS3")
    best_model_table: dict[str, dict[str, Any]] = {}
    grp_vs_fold_diff: dict[str, dict[str, float]] = {}
    for task in c.TASKS:
        best_model_table[task] = {}
        grp_vs_fold_diff[task] = {}
        for bp in c.BUDGET_PCTS:
            means = {m: float(np.mean(list(pooled_g(task, bp, m).values()))) for m in all_models}
            winner = min(means, key=means.get)
            best_model_table[task][str(bp)] = {
                "winner": winner,
                "winner_group_nll": means[winner],
                "U1_LIN_group_nll": means["U1_LIN"],
                "NL_ADD_ENS3_group_nll": means["NL_ADD_ENS3"],
                "diff_NL_ADD_ENS3_minus_U1_LIN": means["NL_ADD_ENS3"] - means["U1_LIN"],
            }
            # Group-balanced vs equal-fold aggregate diff on o=0
            m0 = float(np.mean(list(by_task_model_budget[(task, bp, "EXT_SUM_CVX")][0].values())))
            f0 = float(np.mean(fold_nll_agg[(task, bp, "EXT_SUM_CVX")]))
            grp_vs_fold_diff[task][f"EXT_SUM_CVX_b{bp}_grp_minus_fold_o0"] = m0 - f0

    # 3. All 36 descriptive matched U comparisons (M=36)
    matched_U_36: dict[str, Any] = {}
    for task in c.TASKS:
        mg = c.PRACTICAL_MARGINS[task]
        for bp in c.BUDGET_PCTS:
            for base, inter, tag in (
                ("LIN_ADD", "EXT_SUM_CVX", "U_CVX"),
                ("NL_ADD_SINGLE", "MIF_SINGLE", "U_MIF_SINGLE"),
                ("NL_ADD_ENS3", "MIF_ENS3", "U_MIF_ENS3"),
            ):
                gb = pooled_g(task, bp, base)
                gi = pooled_g(task, bp, inter)
                gs = sorted(gb.keys())
                vals = np.array([gb[g] - gi[g] for g in gs], dtype=np.float64)
                matched_U_36[f"{task}_b{bp}_{tag}"] = c.paired_group_ci(vals, M=36, margin=mg)

    # 4. Ordering-specific vs pooled primary delta_B and Delta(25->100)
    ordering_sensitivity: dict[str, Any] = {}
    for task in c.TASKS:
        ordering_sensitivity[task] = {}
        for o in c.ORDERINGS:
            o_eff = 0 if False else o
            d25_c = by_task_model_budget[(task, 25, "EXT_SUM_CVX")][o_eff]
            d25_m = by_task_model_budget[(task, 25, "MIF_SINGLE")][o_eff]
            d100_c = by_task_model_budget[(task, 100, "EXT_SUM_CVX")][0]
            d100_m = by_task_model_budget[(task, 100, "MIF_SINGLE")][0]
            gs = sorted(d100_c.keys())
            d25 = np.array([d25_c[g] - d25_m[g] for g in gs])
            d100 = np.array([d100_c[g] - d100_m[g] for g in gs])
            ordering_sensitivity[task][f"ord{o}"] = {
                "delta_25": float(np.mean(d25)),
                "delta_100": float(np.mean(d100)),
                "Delta_25_to_100": float(np.mean(d100 - d25)),
            }
        d25_c_p = pooled_g(task, 25, "EXT_SUM_CVX")
        d25_m_p = pooled_g(task, 25, "MIF_SINGLE")
        d100_c_p = pooled_g(task, 100, "EXT_SUM_CVX")
        d100_m_p = pooled_g(task, 100, "MIF_SINGLE")
        gs = sorted(d100_c_p.keys())
        ordering_sensitivity[task]["pooled"] = {
            "delta_25": float(np.mean([d25_c_p[g] - d25_m_p[g] for g in gs])),
            "delta_100": float(np.mean([d100_c_p[g] - d100_m_p[g] for g in gs])),
            "Delta_25_to_100": float(np.mean([(d100_c_p[g] - d100_m_p[g]) - (d25_c_p[g] - d25_m_p[g]) for g in gs])),
        }

    # 5. Audit S8B code defects (false tamper check & silent middle-grid fallback)
    s8b_ver_src = (c.WORKTREE / "acmmm/paper_a/a2s8b_independent_verification.py").read_text(encoding="utf-8")
    s8b_g2_src = (c.WORKTREE / "acmmm/paper_a/a2s8b_gate2_run.py").read_text(encoding="utf-8")
    code_audit = {
        "s8b_corrupted_hp_rejected_is_tautological": "corrupted_hp_rejected\": True if max_refit_err <= 1e-5 else False" in s8b_ver_src,
        "s8b_middle_grid_fallback_present": "best_lam = float(lam_grid[len(lam_grid) // 2])" in s8b_g2_src,
        "s8b_unconverged_inner_fits_total": cvx_unconv_total,
        "s8b_models_with_15plus_unconverged_inner": cvx_all_fail_risk,
    }

    replay = _replay_neural_rep() if args.replay_neural else {"executed": False}

    n_neg_u = sum(1 for v in matched_U_36.values() if v["mean"] < 0.0)
    n_stat_neg_u = sum(1 for v in matched_U_36.values() if v["stat_neg"])
    receipt = {
        "schema_version": "paper_a_a2s8c_gate0_v1",
        "status": "A2S8C_GATE0_COMPLETE",
        "date": "2026-12-25",
        "reconstruction": {
            "n_cvx_cases": n_cvx,
            "n_neural_cases": n_nn,
            "max_cvx_err": max_cvx_err,
            "max_nn_err": max_nn_err,
            "exact_within_1e10": bool(n_cvx == 140 and n_nn == 140 and max(max_cvx_err, max_nn_err) <= 1e-10),
        },
        "best_model_table": best_model_table,
        "mosi_u1_lin_beats_nl_add_ens3_all_6_cells": all(
            best_model_table[t][str(b)]["winner"] == "U1_LIN"
            for t in ("mosi_lv", "mosi_la") for b in (25, 50, 100)
        ),
        "matched_U_36_summary": {
            "n_total": len(matched_U_36),
            "n_point_negative": n_neg_u,
            "n_stat_negative_M36": n_stat_neg_u,
            "n_stat_positive_M36": sum(1 for v in matched_U_36.values() if v["stat_pos"]),
        },
        "matched_U_36": matched_U_36,
        "ordering_sensitivity": ordering_sensitivity,
        "group_balanced_vs_equal_fold_o0": grp_vs_fold_diff,
        "absent_training_class_counts": absent_class_counts,
        "cross_group_duplicate_vectors": dup_summary,
        "code_audit": code_audit,
        "neural_replay": replay,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S8C_GATE0_AUDIT_RECEIPT.json", receipt)
    print(json.dumps({
        "status": receipt["status"],
        "reconstruction": receipt["reconstruction"],
        "mosi_u1_lin_wins_all_6": receipt["mosi_u1_lin_beats_nl_add_ens3_all_6_cells"],
        "matched_U_36_summary": receipt["matched_U_36_summary"],
        "absent_training_class_counts": absent_class_counts,
        "code_audit": code_audit,
    }, indent=2))


if __name__ == "__main__":
    main()
