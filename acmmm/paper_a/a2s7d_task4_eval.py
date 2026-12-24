"""A2-S7D Task 4: Scientific evaluation, learning curves, EMAP L/U/G, and isolated contrasts.

Decoupled analysis pass: reads cached Task 2, Task 3, and historical R2 artifacts only.
Never triggers training or projection reruns.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s7d_common as c
from acmmm.paper_a import a2s7d_metrics as met


def _load_task2(stage: Path) -> list[dict[str, Any]]:
    t2_dir = stage / "task2_v1"
    out = []
    for seed in c.COMM_SEEDS:
        p = t2_dir / f"seed{seed}.json"
        if not p.is_file():
            raise RuntimeError(f"missing Task 2 seed file: {p}")
        out.append(c.read_json(p))
    return out


def _load_task3(stage: Path) -> dict[tuple[str, int, str, int], dict[str, Any]]:
    t3_root = stage / "task3_v1"
    out = {}
    if not t3_root.exists():
        return out
    for space in c.SPACES:
        for budget in c.BUDGETS:
            for regime in c.REGIME_NAMES:
                d = t3_root / f"{space}_n{budget}_{regime}"
                if not d.exists():
                    continue
                for seed in c.COMM_SEEDS:
                    p = d / f"seed{seed}.json"
                    if p.is_file():
                        out[(space, budget, regime, seed)] = c.read_json(p)
    return out


def _load_hist_r2_synergy() -> dict[str, Any]:
    p = c.PUBLIC_RECEIPT_DIR / "A2S7CR2_CORRECTED_A2S7C_STATISTICAL_RESULTS_RECEIPT.json"
    d = c.read_json(p)
    rows = [r for r in d.get("metrics_rows", []) if r.get("task") == "comm_synergy" and r.get("condition") == "FULL"]
    return {r["arch"]: r for r in rows}


def _avg_metric_dict(inits: list[dict[str, Any]], key: str) -> dict[str, float | None]:
    fields = ("nll", "balanced_accuracy", "auroc", "auprc", "positive_recall",
              "predicted_positive_rate", "brier", "ece_10bin",
              "calibration_slope", "calibration_intercept")
    out: dict[str, float | None] = {}
    for f in fields:
        vals = [r[key].get(f) for r in inits if r.get(key) and r[key].get(f) is not None and math.isfinite(r[key][f])]
        out[f] = float(np.mean(vals)) if vals else None
    return out


def summarize_task2(t2_seeds: list[dict[str, Any]], M_contrast: int) -> dict[str, Any]:
    # Group per-seed metrics by (space, budget, regime, model)
    by_key: dict[tuple[str, int, str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    probe_by_space: dict[str, dict[str, list[float]]] = {
        sp: defaultdict(list) for sp in c.SPACES
    }
    for sd in t2_seeds:
        seed = int(sd["seed"])
        for sp, ps in sd["probe_summary"].items():
            for k, v in ps.items():
                if isinstance(v, (int, float)):
                    probe_by_space[sp][k].append(float(v))
        for rec in sd["records"]:
            key = (rec["space"], int(rec["budget"]), rec["regime"], rec["model"])
            by_key[key][seed] = rec

    probe_summary = {
        sp: {k: met.paired_summary(vs, M=None) for k, vs in d.items()}
        for sp, d in probe_by_space.items()
    }

    metric_fields = ("nll", "balanced_accuracy", "auroc", "auprc", "positive_recall",
                     "predicted_positive_rate", "brier", "ece_10bin",
                     "calibration_slope", "calibration_intercept")
    model_rows = []
    for (sp, b, reg, mdl), sdict in sorted(by_key.items()):
        if len(sdict) != len(c.COMM_SEEDS):
            continue
        row: dict[str, Any] = {
            "space": sp, "budget": b, "regime": reg, "model": mdl,
            "n_seeds": len(sdict),
            "attr_label_budget": sdict[c.COMM_SEEDS[0]]["attr_label_budget"],
            "pair_label_budget": sdict[c.COMM_SEEDS[0]]["pair_label_budget"],
            "uses_official_perm": bool(sdict[c.COMM_SEEDS[0]]["uses_official_perm"]),
            "structural_prior_sensitivity": bool(sdict[c.COMM_SEEDS[0]].get("structural_prior_sensitivity", False)),
            "metrics": {},
        }
        for f in metric_fields:
            vals = [sdict[s]["metrics"].get(f) for s in c.COMM_SEEDS]
            vals = [float(v) for v in vals if v is not None and math.isfinite(v)]
            row["metrics"][f] = met.paired_summary(vals, M=None) if vals else None
        if any("perm_recovery_acc" in sdict[s] for s in c.COMM_SEEDS):
            row["perm_recovery_acc"] = met.paired_summary(
                [float(sdict[s]["perm_recovery_acc"]) for s in c.COMM_SEEDS], M=None
            )
        model_rows.append(row)

    # Paired contrasts (positive delta NLL means FIRST model has higher NLL / worse than SECOND,
    # so we report utility = NLL(second) - NLL(first) clearly labeled!).
    def get_nll(sp: str, b: int, reg: str, mdl: str) -> np.ndarray | None:
        d = by_key.get((sp, b, reg, mdl))
        if not d or len(d) != len(c.COMM_SEEDS):
            return None
        return np.array([float(d[s]["metrics"]["nll"]) for s in c.COMM_SEEDS], dtype=np.float64)

    contrasts = []
    def add_c(name: str, sp: str, b: int, a: tuple[str, int, str, str], ref: tuple[str, int, str, str]):
        va = get_nll(*a)
        vr = get_nll(*ref)
        if va is None or vr is None:
            return
        # Utility of model `a` relative to `ref`: NLL(ref) - NLL(a) > 0 favors `a`
        u = vr - va
        contrasts.append({
            "contrast": name, "space": sp, "budget": b,
            "model": a[3], "ref": ref[3],
            "definition": f"NLL({ref[3]}) - NLL({a[3]}) (>0 favors {a[3]})",
            **met.paired_summary(u, M=M_contrast, margin=c.PRACTICAL_MARGIN),
        })

    for sp in c.SPACES:
        for b in c.BUDGETS:
            # Relationship learnability vs PREV
            for reg, mdl in [("B", "B_BILINEAR"), ("B", "B_PERM_PRIOR"),
                             ("D", "D_BILINEAR"), ("D", "D_PERM_PRIOR"),
                             ("E", "E_ADD"), ("E", "E_BILINEAR")]:
                add_c(f"{mdl}_vs_PREV", sp, b, (sp, b, reg, mdl), (sp, b, "BASE", "PREV"))
            # Positive interaction utility over matched ADD
            add_c("B_BILINEAR_vs_B_ADD", sp, b, (sp, b, "B", "B_BILINEAR"), (sp, b, "B", "B_ADD"))
            add_c("D_BILINEAR_vs_D_ADD", sp, b, (sp, b, "D", "D_BILINEAR"), (sp, b, "D", "D_ADD"))
            if sp == "d32":
                add_c("E_BILINEAR_vs_E_ADD", sp, b, (sp, b, "E", "E_BILINEAR"), (sp, b, "E", "E_ADD"))
            # Value of known official permutation rule (C_SOFT vs D_BILINEAR, A_ORACLE vs B_BILINEAR)
            add_c("C_SOFT_vs_D_BILINEAR", sp, b, (sp, 0, "C", "C_SOFT"), (sp, b, "D", "D_BILINEAR"))
            add_c("A_ORACLE_vs_B_BILINEAR", sp, b, (sp, 0, "A", "A_ORACLE"), (sp, b, "B", "B_BILINEAR"))
            # Structural prior sensitivity (perm-prior vs unconstrained bilinear)
            add_c("B_PERM_vs_B_BILINEAR", sp, b, (sp, b, "B", "B_PERM_PRIOR"), (sp, b, "B", "B_BILINEAR"))
            add_c("D_PERM_vs_D_BILINEAR", sp, b, (sp, b, "D", "D_PERM_PRIOR"), (sp, b, "D", "D_BILINEAR"))

    # Representation sensitivity raw - d32 for key models (NLL(d32) - NLL(raw) > 0 favors raw)
    rep_contrasts = []
    for (reg, mdl, b_key) in [("C", "C_SOFT", 0), ("C", "C_HARD", 0)] + [
        ("D", "D_BILINEAR", b) for b in c.BUDGETS
    ] + [("D", "D_PERM_PRIOR", b) for b in c.BUDGETS]:
        vr = get_nll("raw", b_key, reg, mdl)
        vd = get_nll("d32", b_key, reg, mdl)
        if vr is not None and vd is not None:
            rep_contrasts.append({
                "model": mdl, "budget": b_key,
                "definition": "NLL(d32) - NLL(raw) (>0 favors raw)",
                **met.paired_summary(vd - vr, M=None, margin=c.PRACTICAL_MARGIN),
            })

    return {
        "probe_summary": probe_summary,
        "model_rows": model_rows,
        "contrasts": contrasts,
        "representation_contrasts": rep_contrasts,
    }


def summarize_task3(t3_data: dict[tuple[str, int, str, int], dict[str, Any]],
                    M_util: int, M_emap: int) -> dict[str, Any]:
    if not t3_data:
        return {"available": False, "model_rows": [], "utility_rows": [], "emap_rows": []}

    model_rows = []
    utility_rows = []
    emap_rows = []
    cap_imbal_rows = []

    for space in c.SPACES:
        for budget in c.BUDGETS:
            for regime in c.REGIME_NAMES:
                seeds = [s for s in c.COMM_SEEDS if (space, budget, regime, s) in t3_data]
                if len(seeds) != len(c.COMM_SEEDS):
                    continue
                per_arch_nll: dict[str, np.ndarray] = {}
                per_arch_d1: dict[str, np.ndarray] = {}
                per_arch_d2: dict[str, np.ndarray] = {}
                for arch in c.ARCHS:
                    seed_metrics = [
                        _avg_metric_dict(t3_data[(space, budget, regime, s)]["archs"][arch]["inits"], "metrics_full")
                        for s in seeds
                    ]
                    nlls = np.array([m["nll"] for m in seed_metrics], dtype=np.float64)
                    per_arch_nll[arch] = nlls
                    ms = {}
                    for f in ("nll", "balanced_accuracy", "auroc", "auprc", "positive_recall",
                              "predicted_positive_rate", "brier", "ece_10bin",
                              "calibration_slope", "calibration_intercept"):
                        vs = [m[f] for m in seed_metrics if m[f] is not None]
                        ms[f] = met.paired_summary(vs, M=None) if vs else None
                    epochs = [t3_data[(space, budget, regime, s)]["archs"][arch]["selected_epochs"] for s in seeds]
                    model_rows.append({
                        "space": space, "budget": budget, "regime": regime, "arch": arch,
                        "n_seeds": len(seeds), "mean_selected_epochs": float(np.mean(epochs)),
                        "metrics": ms,
                    })
                    if arch in ("CONCAT", "RES", "LRTF", "MIF"):
                        d1_m = [
                            _avg_metric_dict(t3_data[(space, budget, regime, s)]["archs"][arch]["inits"], "metrics_D1")
                            for s in seeds
                        ]
                        d2_m = [
                            _avg_metric_dict(t3_data[(space, budget, regime, s)]["archs"][arch]["inits"], "metrics_D2")
                            for s in seeds
                        ]
                        if all(m["nll"] is not None for m in d1_m):
                            per_arch_d1[arch] = np.array([m["nll"] for m in d1_m], dtype=np.float64)
                            per_arch_d2[arch] = np.array([m["nll"] for m in d2_m], dtype=np.float64)

                # Primary utility U = NLL(ADD) - NLL(interaction) (>0 favors interaction)
                add_nll = per_arch_nll["ADD"]
                for arch in ("CONCAT", "RES", "LRTF", "MIF"):
                    u = add_nll - per_arch_nll[arch]
                    utility_rows.append({
                        "space": space, "budget": budget, "regime": regime, "arch": arch,
                        "definition": "U = NLL(ADD) - NLL(arch) (>0 favors interaction)",
                        **met.paired_summary(u, M=M_util, margin=c.PRACTICAL_MARGIN),
                    })
                    if arch in per_arch_d1:
                        l1 = per_arch_d1[arch] - per_arch_nll[arch]
                        l2 = per_arch_d2[arch] - per_arch_nll[arch]
                        g1 = l1 - u
                        g2 = l2 - u
                        emap_rows.append({
                            "space": space, "budget": budget, "regime": regime, "arch": arch,
                            "L_D1": met.paired_summary(l1, M=M_emap, margin=c.PRACTICAL_MARGIN),
                            "L_D2": met.paired_summary(l2, M=M_emap, margin=c.PRACTICAL_MARGIN),
                            "U": met.paired_summary(u, M=M_util, margin=c.PRACTICAL_MARGIN),
                            "G_D1": met.paired_summary(g1, M=M_emap, margin=c.PRACTICAL_MARGIN),
                            "G_D2": met.paired_summary(g2, M=M_emap, margin=c.PRACTICAL_MARGIN),
                            "D2_minus_D1": met.paired_summary(l2 - l1, M=None, margin=c.PRACTICAL_MARGIN),
                        })

    # Balanced-vs-natural contrast for each (space, budget, arch)
    for space in c.SPACES:
        for budget in c.BUDGETS:
            for arch in ("ADD", "CONCAT", "RES", "LRTF", "MIF"):
                seeds_n = [s for s in c.COMM_SEEDS if (space, budget, "natural", s) in t3_data]
                seeds_b = [s for s in c.COMM_SEEDS if (space, budget, "balanced_prior_corrected", s) in t3_data]
                if len(seeds_n) == len(c.COMM_SEEDS) and len(seeds_b) == len(c.COMM_SEEDS):
                    nll_n = np.array([_avg_metric_dict(t3_data[(space, budget, "natural", s)]["archs"][arch]["inits"], "metrics_full")["nll"] for s in c.COMM_SEEDS])
                    nll_b = np.array([_avg_metric_dict(t3_data[(space, budget, "balanced_prior_corrected", s)]["archs"][arch]["inits"], "metrics_full")["nll"] for s in c.COMM_SEEDS])
                    cap_imbal_rows.append({
                        "contrast": "balanced_minus_natural_utility",
                        "space": space, "budget": budget, "arch": arch,
                        "definition": "NLL(natural) - NLL(balanced_prior_corrected) (>0 favors balanced)",
                        **met.paired_summary(nll_n - nll_b, M=None, margin=c.PRACTICAL_MARGIN),
                    })

    return {
        "available": True,
        "model_rows": model_rows,
        "utility_rows": utility_rows,
        "emap_rows": emap_rows,
        "imbalance_contrasts": cap_imbal_rows,
    }


def main() -> None:
    t0 = time.time()
    stage = c.stage()
    cfg = c.read_json(c.config_path())
    mf = cfg["multiplicity_families"]

    t2_seeds = _load_task2(stage)
    t3_data = _load_task3(stage)
    r2_hist = _load_hist_r2_synergy()

    t2_sum = summarize_task2(t2_seeds, M_contrast=int(mf["task2_primary_contrasts"]))
    t3_sum = summarize_task3(t3_data, M_util=int(mf["task3_primary_utility"]), M_emap=int(mf["task3_emap_reliance_gap"]))

    hist_summary = {
        arch: {
            "nll": r.get("nll_mean_obs"),
            "balanced_accuracy": r.get("balanced_accuracy"),
            "auroc": r.get("auroc"),
            "auprc": r.get("average_precision"),
        }
        for arch, r in r2_hist.items()
    }

    receipt = {
        "schema_version": "paper_a_a2s7d_task4_results_v1",
        "status": "A2S7D_RESULTS_COMPUTED",
        "date": "2026-12-24",
        "frozen_config_sha256": c.sha_file(c.config_path()),
        "historical_r2_matched_synergy": hist_summary,
        "task2": t2_sum,
        "task3": t3_sum,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S7D_SCIENTIFIC_RESULTS_RECEIPT.json", receipt)
    print(json.dumps({
        "status": receipt["status"],
        "n_task2_models": len(t2_sum["model_rows"]),
        "n_task3_models": len(t3_sum["model_rows"]),
        "n_task3_utility_rows": len(t3_sum["utility_rows"]),
        "n_task3_emap_rows": len(t3_sum["emap_rows"]),
        "elapsed_s": receipt["elapsed_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
