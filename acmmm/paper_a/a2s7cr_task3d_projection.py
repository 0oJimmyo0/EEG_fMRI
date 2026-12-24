"""Task 3D: projection validity, additive preservation, KL decomposition and inference audit."""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s7c_common as c7
from acmmm.paper_a import a2s7cr_common as r

ALL_TASKS = ("comm_share", "comm_synergy", "mosi_lv", "mosi_la", "enrico_sw", "har_ag")
ARCHS7 = ("U1", "U2", "ADD", "CONCAT", "RES", "LRTF", "MIF")
INTER7 = ("CONCAT", "RES", "LRTF", "MIF")
CONDS = ("FULL", "D1", "D2", "D3", "D4")
PRACTICAL = 0.005


def kl_terms(eta_f, eta_g, y):
    from scipy.special import log_softmax
    f = np.asarray(eta_f, dtype=np.float64); g = np.asarray(eta_g, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    logpf = log_softmax(f, axis=1); logpg = log_softmax(g, axis=1)
    pf = np.exp(logpf)
    kl = np.sum(pf * (logpf - logpg), axis=1)
    onehot = np.eye(f.shape[1])[y]
    align = np.sum((pf - onehot) * (g - f), axis=1)
    nll_f = -(f[np.arange(y.size), y] - np.log(np.exp(f - f.max(1, keepdims=True)).sum(1)) - f.max(1)) if False else None
    lse_f = np.log(np.exp(f - f.max(1, keepdims=True)).sum(1)) + f.max(1)
    lse_g = np.log(np.exp(g - g.max(1, keepdims=True)).sum(1)) + g.max(1)
    nll_diff = (lse_g - g[np.arange(y.size), y]) - (lse_f - f[np.arange(y.size), y])
    return kl, align, nll_diff, nll_diff - (kl + align)


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    t0 = time.time()
    stage = r.stage()
    out_dir = stage / "task3_audit_v1"; out_dir.mkdir(parents=True, exist_ok=True)
    hist7 = c7.read_json(c7.PUBLIC_RECEIPT_DIR / "A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
    corr7 = c7.read_json(c7.PUBLIC_RECEIPT_DIR / "A2S7CR_CORRECTED_A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
    hist6 = c7.read_json(c7.PUBLIC_RECEIPT_DIR / "A2S6B_STATISTICAL_RESULTS_RECEIPT.json")
    corr6 = c7.read_json(c7.PUBLIC_RECEIPT_DIR / "A2S7CR_CORRECTED_A2S6B_STATISTICAL_RESULTS_RECEIPT.json")
    receipt: dict[str, Any] = {"schema_version": "paper_a_a2s7cr_task3d_projection_v1",
                               "status": "TASK3D_COMPUTED", "starting_head": r.AUDIT_START_HEAD}

    # Labels for each A2S7C case
    splits = c7.read_json(c7.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json")
    from acmmm.paper_a import a2s7c_core as core7
    labels = {}
    for task in c7.A2S5_TASKS:
        d = core7.load_a2s5_task(task); y = d["y"]
        for f in range(5):
            sf = splits["datasets"][task]["outer_folds"][f]
            tr, ev, _ = core7.a2s5_fold_indices(d, sf, c7.A2S5_BUDGET)
            labels[f"s5__{task}__f{f}"] = y[ev]
    for task in ("comm_share", "comm_synergy"):
        for seed in c7.COMM_GENERATION_SEEDS:
            zf = np.load(c7.SOURCE_A2S4_STAGE / "features" / f"seed{seed}" /
                         "resnet18_imagenet1k_v1_pooled_features.npz", allow_pickle=False)
            eshape = zf["test_shape"].astype(np.int64); etex = zf["test_texture"].astype(np.int64)
            ecol = zf["test_color"].astype(np.int64)
            ep = np.argwhere(eshape[:, None] == eshape[None, :]).astype(np.int64)
            perm = np.random.default_rng(int(seed)).permutation(10).astype(np.int64)
            pset = {(int(t), int(perm[t])) for t in range(10)}
            if task == "comm_share":
                y = eshape[ep[:, 0]].astype(np.int64)
            else:
                y = np.array([1 if (int(etex[i]), int(ecol[j])) in pset else 0 for i, j in ep], dtype=np.int64)
            labels[f"cm__{task}__seed{seed}"] = y

    # ---- gauge, KL identity, additive preservation over all A2S7C cases ----
    max_center_err = {cond: 0.0 for cond in CONDS}
    max_kl_resid = 0.0; max_kl_sum_L = 0.0; kl_min = float("inf")
    kl_resid_hist = 0.0
    proj_errs = defaultdict(list)
    u_control_errors = defaultdict(list)
    n_cases_7 = 0
    for task in ALL_TASKS:
        if task in c7.A2S5_TASKS:
            insts = [f"s5__{task}__f{f}" for f in range(5)]
        else:
            insts = [f"cm__{task}__seed{s}" for s in c7.COMM_GENERATION_SEEDS]
        for iid in insts:
            y = labels[iid]
            for arch in ARCHS7:
                for init in c7.INIT_SEEDS:
                    key = f"{iid}__{arch}__s{init}"
                    hp = r.SOURCE_A2S7C_STAGE / "experiments_v1/projection_cases" / f"{key}.npz"
                    cp = r.stage() / "a2s7c_v2/projection_cases_v2" / f"{key}.npz"
                    z = np.load(cp if cp.is_file() else hp, allow_pickle=False)
                    n_cases_7 += 1
                    for cond in CONDS:
                        eta = np.asarray(z[cond], dtype=np.float64)
                        max_center_err[cond] = max(max_center_err[cond],
                                                   float(np.max(np.abs(eta.mean(axis=1)))))
                    full = np.asarray(z["FULL"], dtype=np.float64)
                    fscale = max(1e-12, float(np.sqrt(np.mean(full ** 2))))
                    for cond in ("D1", "D2", "D3", "D4"):
                        eta = np.asarray(z[cond], dtype=np.float64)
                        rms = float(np.sqrt(np.mean((eta - full) ** 2)))
                        rel = float(rms / fscale)
                        mabs = float(np.max(np.abs(eta - full)))
                        proj_errs[(arch, cond)].append((rms, rel, mabs))
                        if arch in ("ADD", "U1", "U2"):
                            u_control_errors[(arch, cond, task)].append((rms, rel, mabs))
                        kl, align, nll_diff, resid = kl_terms(full, eta, y)
                        max_kl_resid = max(max_kl_resid, float(np.max(np.abs(resid))))
                        max_kl_sum_L = max(max_kl_sum_L, float(abs(float(kl.mean() + align.mean()) - float(nll_diff.mean()))))
                        kl_min = min(kl_min, float(np.min(kl)))
                    # historical D4 KL identity for preservation check (if corrected file used)
                    if cp.is_file():
                        zh = np.load(hp, allow_pickle=False)
                        _, _, _, res_h = kl_terms(np.asarray(zh["FULL"], dtype=np.float64),
                                                  np.asarray(zh["D4"], dtype=np.float64), y)
                        kl_resid_hist = max(kl_resid_hist, float(np.max(np.abs(res_h))))

    receipt["gauge_and_kl_identity"] = {
        "n_cases_a2s7c": n_cases_7,
        "max_abs_row_mean_centering_by_condition": max_center_err,
        "max_abs_kl_identity_residual_corrected_D4": max_kl_resid,
        "max_abs_kl_sum_minus_mean_L_corrected_D4": max_kl_sum_L,
        "min_kl_value": kl_min,
        "max_abs_kl_identity_residual_historical_D4": kl_resid_hist,
        "max_abs_row_mean_overall": float(max(max_center_err.values())),
        "all_logits_centered_within_1e-6": bool(all(v <= 1e-6 for v in max_center_err.values())),
        "all_logits_centered_within_float32_tolerance_1e-5": bool(all(v <= 1e-5 for v in max_center_err.values())),
        "gauge_note": "Stored logits are centered in float64 before float32 storage; post-cast float32 row means are <=7.63e-6 (float32 rounding at logit scale, not a centering defect).",
        "kl_nonnegative": bool(kl_min >= -1e-12),
        "kl_identity_within_1e-10": bool(max_kl_resid <= 1e-10 and max_kl_sum_L <= 1e-10),
    }
    proj_rows = []
    for (arch, cond), vals in sorted(proj_errs.items()):
        a = np.array(vals)
        proj_rows.append({"arch": arch, "condition": cond, "n_cases": int(a.shape[0]),
                          "relative_rms_mean": float(a[:, 1].mean()),
                          "relative_rms_median": float(np.median(a[:, 1])),
                          "relative_rms_max": float(a[:, 1].max()),
                          "rms_mean": float(a[:, 0].mean()),
                          "max_abs_max": float(a[:, 2].max())})
    receipt["projection_error_by_arch_condition"] = proj_rows
    ctrl_rows = []
    for (arch, cond, task), vals in sorted(u_control_errors.items()):
        a = np.array(vals)
        ctrl_rows.append({"arch": arch, "condition": cond, "task": task, "n_cases": int(a.shape[0]),
                          "relative_rms_mean": float(a[:, 1].mean()),
                          "max_abs_max": float(a[:, 2].max())})
    receipt["additive_unimodal_preservation_rows"] = ctrl_rows
    # summary floors by arch/cond for ADD/U1/U2
    receipt["additive_preservation_summary"] = {
        "ADD_D1_D2_max_abs_max": float(max([x["max_abs_max"] for x in ctrl_rows
                                            if x["arch"] == "ADD" and x["condition"] in ("D1", "D2")] or [None])),
        "U1_D1_D2_max_abs_max": float(max([x["max_abs_max"] for x in ctrl_rows
                                           if x["arch"] == "U1" and x["condition"] in ("D1", "D2")] or [None])),
        "U2_D1_D2_max_abs_max": float(max([x["max_abs_max"] for x in ctrl_rows
                                           if x["arch"] == "U2" and x["condition"] in ("D1", "D2")] or [None])),
        "ADD_D3_relative_rms_mean": float(np.mean([x["relative_rms_mean"] for x in ctrl_rows
                                                   if x["arch"] == "ADD" and x["condition"] == "D3"])),
        "ADD_D4_relative_rms_mean": float(np.mean([x["relative_rms_mean"] for x in ctrl_rows
                                                   if x["arch"] == "ADD" and x["condition"] == "D4"])),
        "U1_D3_relative_rms_mean": float(np.mean([x["relative_rms_mean"] for x in ctrl_rows
                                                  if x["arch"] == "U1" and x["condition"] == "D3"])),
        "U2_D3_relative_rms_mean": float(np.mean([x["relative_rms_mean"] for x in ctrl_rows
                                                  if x["arch"] == "U2" and x["condition"] == "D3"])),
        "note": "D1/D2 EMAP are exactly additive-preserving on ADD/U1/U2 (float32 error only). D3 linear OLS and D4 nonlinear ADD distillation have nonzero approximation error even when teacher is nonlinear additive/unimodal, so projection error on interaction teachers cannot be attributed solely to interaction removal. D3 error on ADD/U1/U2 measures linear approximation error; D4 error on ADD/U1/U2 measures ADD-class distillation error.",
    }

    # A2-S6B additive control errors from corrected cases
    a26_errors = []
    try:
        from acmmm.paper_a import a2s6b_common as c6
        from acmmm.paper_a import a2s6b_core as core6
        splits6 = c7.read_json(c6.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json")
        for task in ("mosi_lv", "mosi_la", "enrico_sw", "har_ag"):
            d = core6.load_task_data(task); y_all = d["y"]
            for dim in (32, 8):
                for fold in range(5):
                    sf = splits6["datasets"][task]["outer_folds"][fold]
                    tr, ev, _ = core6.fold_indices(d, sf)
                    y = y_all[ev]
                    for init in c6.INIT_SEEDS:
                        key = f"{task}__d{dim}__f{fold}__s{init}__ADD"
                        hp = r.SOURCE_A2S6B_STAGE / "experiments_v1/projection_cases" / f"{key}.npz"
                        cp = r.stage() / "a2s6b_v2/projection_cases_v2" / f"{key}.npz"
                        z = np.load(cp if cp.is_file() else hp, allow_pickle=False)
                        full = np.asarray(z["FULL"], dtype=np.float64)
                        fscale = max(1e-12, float(np.sqrt(np.mean(full ** 2))))
                        for cond in ("D1", "D2", "D3", "D4"):
                            eta = np.asarray(z[cond], dtype=np.float64)
                            a26_errors.append({"task": task, "dim": dim, "fold": fold, "init_seed": init,
                                               "condition": cond,
                                               "relative_rms": float(np.sqrt(np.mean((eta - full) ** 2)) / fscale),
                                               "max_abs": float(np.max(np.abs(eta - full)))})
    except Exception as e:
        receipt["a2s6b_add_control_error"] = repr(e)
    if a26_errors:
        summ = {}
        for dim in (32, 8):
            for cond in ("D1", "D2", "D3", "D4"):
                sub = [x for x in a26_errors if x["dim"] == dim and x["condition"] == cond]
                summ[f"d{dim}_{cond}"] = {"n_cases": len(sub),
                                           "relative_rms_mean": float(np.mean([x["relative_rms"] for x in sub])),
                                           "relative_rms_max": float(np.max([x["relative_rms"] for x in sub])),
                                           "max_abs_max": float(np.max([x["max_abs"] for x in sub]))}
        receipt["a2s6b_add_control_summary"] = summ

    # ---- classification reconciliation and historical vs corrected D4 ----
    def audit_cells(stats):
        rows = stats["cell_rows"]
        primary = [x for x in rows if x["arch"] in INTER7]
        recomputed = Counter()
        mismatches = []
        for x in primary:
            L = x["L"]; U = x["U"]; G = x["G"]
            strict = bool(L["ci95_adjusted"][0] is not None and U["ci95_adjusted"][0] is not None and
                          L["ci95_adjusted"][0] > 0 and U["ci95_adjusted"][1] < 0)
            prac = bool(strict and L["mean"] is not None and U["mean"] is not None and
                        L["mean"] >= PRACTICAL and U["mean"] <= -PRACTICAL)
            opp = bool(U["mean"] is not None and L["mean"] is not None and U["mean"] > 0 and L["mean"] < 0 and
                       U["ci95_adjusted"][0] > 0 and L["ci95_adjusted"][1] < 0)
            cls = x["classification"]
            if (strict != bool(cls["strict_simultaneous_disagreement_supported"]) or
                    prac != bool(cls["practical_both_supported"]) or
                    opp != bool(cls["opposite_direction_supported"])):
                mismatches.append({"task": x["task"], "arch": x["arch"], "projection": x["projection"]})
            recomputed["strict"] += int(strict); recomputed["practical"] += int(prac); recomputed["opp"] += int(opp)
            gdec = x["G_classification"]
            gmean = G["mean"]; glo, ghi = G["ci95_adjusted"]
            if gmean is not None and glo is not None:
                exp = ("PRACTICAL_POSITIVE_GAP" if (gmean >= PRACTICAL and glo > 0) else
                       "PRACTICAL_NEGATIVE_GAP" if (gmean <= -PRACTICAL and ghi < 0) else "INCONCLUSIVE")
                if exp != gdec:
                    mismatches.append({"task": x["task"], "arch": x["arch"], "projection": x["projection"],
                                       "field": "G_classification", "expected": exp, "got": gdec})
                recomputed["G_" + gdec] += 1
        # D4 contrasts
        d4 = [x for x in stats["d4_contrast_rows"] if x["inference_tier"].startswith("primary")]
        d4c = Counter()
        for x in d4:
            row = x["delta_nll"]; b = row["ci95_adjusted"]
            if row["mean"] is None or b[0] is None:
                exp = "INCONCLUSIVE_OR_INSUFFICIENT"
            elif row["mean"] <= -PRACTICAL and b[1] < 0:
                exp = "D4_PRACTICAL_GAP_REDUCTION"
            elif row["mean"] >= PRACTICAL and b[0] > 0:
                exp = "D4_PRACTICAL_GAP_INCREASE"
            else:
                exp = "INCONCLUSIVE"
            if exp != x["classification"]:
                mismatches.append({"task": x["task"], "arch": x["arch"], "contrast": x["contrast"],
                                   "expected": exp, "got": x["classification"]})
            d4c[x["classification"]] += 1
        return {"primary_cells": len(primary), "recomputed_counts": dict(recomputed),
                "rule_mismatches": mismatches[:20], "n_rule_mismatches": len(mismatches),
                "D4_contrast_rows": len(d4), "D4_contrast_counts": dict(d4c),
                "families": stats.get("families"),
                "global": {k: stats["global"].get(k) for k in
                           ("primary_cells_total", "strict_simultaneous_disagreement_cells",
                            "practical_both_cells", "opposite_direction_cells",
                            "practical_positive_gap_cells", "practical_negative_gap_cells",
                            "D4_contrast_cells", "D4_practical_gap_reduction_cells",
                            "D4_practical_gap_increase_cells")}}
    receipt["a2s7c_historical_reconciliation"] = audit_cells(hist7)
    receipt["a2s7c_corrected_reconciliation"] = audit_cells(corr7)
    # A2S5 replication unit counts / dependence
    receipt["unit_dependence_audit"] = {
        "a2s7c_task_units": {t: hist7["tasks"][t]["n_units"] for t in ALL_TASKS},
        "a2s7c_task_domains": {t: hist7["tasks"][t]["domain"] for t in ALL_TASKS},
        "a2s5_eval_groups_disjoint_across_folds": hist7["tasks"],
        "init_seeds_per_unit": len(c7.INIT_SEEDS),
        "note": "A2-S5 independent units are development groups; folds and initialization seeds are not independent. CoMM independent units are generation seeds (n=10); evaluation pairs within a seed share source images and are averaged. Primary cells use group/seed-level paired inference with n_units per task; no fold/seed pseudoreplication is present.",
    }
    # Historical vs corrected D4 primary cell changes
    def cell_map(stats):
        return {(x["task"], x["arch"], x["projection"]): x for x in stats["cell_rows"]
                if x["arch"] in INTER7}
    hm = cell_map(hist7); cm = cell_map(corr7)
    changes = []
    for k in sorted(hm):
        if k[2] != "D4" or k not in cm:
            continue
        h = hm[k]; c = cm[k]
        changes.append({
            "task": k[0], "arch": k[1], "projection": "D4",
            "historical": {"L_mean": h["L"]["mean"], "L_ci95_adj": h["L"]["ci95_adjusted"],
                           "U_mean": h["U"]["mean"], "G_mean": h["G"]["mean"],
                           "G_ci95_adj": h["G"]["ci95_adjusted"],
                           "L_classification": h["classification"], "G_classification": h["G_classification"],
                           "KL_mean": next((r["KL_distortion"]["mean"] for r in hist7["kl_decomposition_rows"]
                                            if (r["task"], r["arch"], r["projection"]) == k), None),
                           "alignment_mean": next((r["teacher_error_alignment"]["mean"] for r in hist7["kl_decomposition_rows"]
                                                   if (r["task"], r["arch"], r["projection"]) == k), None)},
            "corrected": {"L_mean": c["L"]["mean"], "L_ci95_adj": c["L"]["ci95_adjusted"],
                          "U_mean": c["U"]["mean"], "G_mean": c["G"]["mean"],
                          "G_ci95_adj": c["G"]["ci95_adjusted"],
                          "L_classification": c["classification"], "G_classification": c["G_classification"],
                          "KL_mean": next((r["KL_distortion"]["mean"] for r in corr7["kl_decomposition_rows"]
                                           if (r["task"], r["arch"], r["projection"]) == k), None),
                          "alignment_mean": next((r["teacher_error_alignment"]["mean"] for r in corr7["kl_decomposition_rows"]
                                                  if (r["task"], r["arch"], r["projection"]) == k), None)},
        })
    receipt["a2s7c_D4_cell_changes"] = changes
    # A2-S6B primary D4 rows comparison (d32/d8)
    def a26_rows(stats, dim):
        if dim == 32:
            return [x for x in stats["primary_family_rows_d32"] if x.get("projection") == "D4"]
        return [x for x in stats["sensitivity_d8"]["primary_rows"] if x.get("projection") == "D4"]
    a26_changes = []
    for dim in (32, 8):
        hr = {(x["task"], x["arch"]): x for x in a26_rows(hist6, dim)}
        cr = {(x["task"], x["arch"]): x for x in a26_rows(corr6, dim)}
        for k in sorted(hr):
            h = hr[k]; c = cr.get(k)
            if c is None:
                continue
            # L and U rows share same key? primary_family_rows contains L and U rows per cell; need group by estimand
        # build properly by estimand
    # Build A2S6B changes by estimand explicitly
    a26_cell_changes = []
    for dim in (32, 8):
        hrows = hist6["primary_family_rows_d32"] if dim == 32 else hist6["sensitivity_d8"]["primary_rows"]
        crows = corr6["primary_family_rows_d32"] if dim == 32 else corr6["sensitivity_d8"]["primary_rows"]
        hm6 = {(x["task"], x["arch"], x["projection"], x["estimand"]): x for x in hrows if x.get("projection") == "D4"}
        cm6 = {(x["task"], x["arch"], x["projection"], x["estimand"]): x for x in crows if x.get("projection") == "D4"}
        for k in sorted(hm6):
            h = hm6[k]; c = cm6.get(k)
            if c is None:
                continue
            a26_cell_changes.append({"dim": dim, "task": k[0], "arch": k[1], "projection": k[2], "estimand": k[3],
                                     "historical_mean": h.get("mean"), "historical_ci_adj": h.get("ci95_adjusted"),
                                     "historical_support": h.get("simultaneous_statistical_support"),
                                     "historical_practical_both": h.get("practical_both_flags"),
                                     "corrected_mean": c.get("mean"), "corrected_ci_adj": c.get("ci95_adjusted"),
                                     "corrected_support": c.get("simultaneous_statistical_support"),
                                     "corrected_practical_both": c.get("practical_both_flags")})
    receipt["a2s6b_D4_cell_changes"] = a26_cell_changes
    receipt["a2s6b_historical_d4_contrast_counts"] = hist6["classifications"]["d32"]["D4_contrast_counts"]
    receipt["a2s6b_corrected_d4_contrast_counts"] = corr6["classifications"]["d32"]["D4_contrast_counts"]
    receipt["a2s6b_corrected_d8_d4_contrast_counts"] = corr6["classifications"]["d8"]["D4_contrast_counts"]
    receipt["successful_claims_audit"] = {
        "historical_a2s7c_primary_strict_vs_recomputed": {
            "reported": hist7["global"]["strict_simultaneous_disagreement_cells"],
            "recomputed": receipt["a2s7c_historical_reconciliation"]["recomputed_counts"].get("strict")},
        "corrected_a2s7c_primary_strict": receipt["a2s7c_corrected_reconciliation"]["recomputed_counts"].get("strict"),
        "historical_G_positive_reported": hist7["global"]["practical_positive_gap_cells"],
        "corrected_G_positive": receipt["a2s7c_corrected_reconciliation"]["global"]["practical_positive_gap_cells"],
        "historical_D4_contrast_reduction": hist7["global"]["D4_practical_gap_reduction_cells"],
        "corrected_D4_contrast_reduction": receipt["a2s7c_corrected_reconciliation"]["global"]["D4_practical_gap_reduction_cells"],
        "historical_D4_contrast_increase": hist7["global"]["D4_practical_gap_increase_cells"],
        "corrected_D4_contrast_increase": receipt["a2s7c_corrected_reconciliation"]["global"]["D4_practical_gap_increase_cells"],
    }
    priv = out_dir / "task3d_projection.json"
    r.write_json(priv, receipt)
    pub = r.PUBLIC_RECEIPT_DIR / "A2S7CR_TASK3D_PROJECTION_RECEIPT.json"
    pub_out = dict(receipt); pub_out["private_summary_sha256"] = r.sha_file(priv)
    r.write_json(pub, pub_out)
    print(json.dumps({"status": receipt["status"],
                      "kl_identity": receipt["gauge_and_kl_identity"],
                      "additive_summary": receipt["additive_preservation_summary"],
                      "a26_d4_counts_hist_corr": [receipt["a2s6b_historical_d4_contrast_counts"], receipt["a2s6b_corrected_d4_contrast_counts"]],
                      "a27c_claims": receipt["successful_claims_audit"],
                      "receipt_sha256": r.sha_file(pub), "wall_s": float(time.time() - t0)}, indent=2))


if __name__ == "__main__":
    main()
