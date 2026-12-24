"""A2-S7D-R Task 1: Multiplicity & inference audit + Task 4 E_BILINEAR vs neural contrasts.

Reconstructs every estimate, SE, CI, and classification directly from per-generation-seed
metrics (no production training). Compares historical vs conservative Bonferroni families:
  - Task 2: M=24 (historical) vs M=72 (actual reported contrasts)
  - Task 3 utility: M=24 (historical) vs M=48 (actual reported rows)
  - Task 3 EMAP: M=48 (historical) vs M=96 (separate L/G) vs M=192 (combined L+G)
Distinguishes:
  - practical magnitude (mean >= 0.005)
  - statistical positive (lo_adj > 0)
  - practical-positive supported (mean >= 0.005 and lo_adj > 0)
  - margin-excluding positive (lo_adj >= 0.005)
Also checks Task 3 gains over PREV, U1, and U2 controls, and paired E_BILINEAR vs neural
contrasts at matched d32 budgets {256, 1024, 4096}.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as tdist

from acmmm.paper_a import a2s7dr_common as c


def _ci_row(vals: list[float] | np.ndarray, M: int, margin: float = c.MARGIN,
            alpha: float = c.ALPHA) -> dict[str, Any]:
    d = np.asarray(vals, dtype=np.float64)
    n = int(d.size)
    df = n - 1
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    ta = float(tdist.ppf(1.0 - alpha / (2.0 * M), df))
    tu = float(tdist.ppf(1.0 - alpha / 2.0, df))
    lo, hi = mean - ta * se, mean + ta * se
    return {
        "n": n, "M": int(M), "mean": mean, "sd": sd, "se": se,
        "t_crit_adj": ta,
        "ci95_unadj": [mean - tu * se, mean + tu * se],
        "ci95_adj": [lo, hi],
        "practical_magnitude_pos": bool(mean >= margin),
        "practical_magnitude_neg": bool(mean <= -margin),
        "stat_pos": bool(lo > 0.0),
        "stat_neg": bool(hi < 0.0),
        "practical_pos_supported": bool(mean >= margin and lo > 0.0),
        "practical_neg_supported": bool(mean <= -margin and hi < 0.0),
        "margin_excl_pos": bool(lo >= margin),
        "margin_excl_neg": bool(hi <= -margin),
    }


def _load_t2_by_seed(hist_stage: Path) -> dict[tuple[str, int, str, str], np.ndarray]:
    tmp: dict[tuple[str, int, str, str], dict[int, float]] = defaultdict(dict)
    for seed in c.COMM_SEEDS:
        d = c.read_json(hist_stage / "task2_v1" / f"seed{seed}.json")
        for r in d["records"]:
            k = (r["space"], int(r["budget"]), r["regime"], r["model"])
            tmp[k][seed] = float(r["metrics"]["nll"])
    return {k: np.array([v[s] for s in c.COMM_SEEDS], dtype=np.float64) for k, v in tmp.items() if len(v) == 10}


def _load_t3_by_seed(hist_stage: Path) -> dict[tuple[str, int, str, str], dict[str, np.ndarray]]:
    out = {}
    for sp in c.SPACES:
        for b in c.BUDGETS:
            for reg in c.REGIMES:
                d = hist_stage / "task3_v1" / f"{sp}_n{b}_{reg}"
                seeds_d = [c.read_json(d / f"seed{s}.json") for s in c.COMM_SEEDS]
                for arch in c.ARCHS:
                    nll = np.array([np.mean([r["metrics_full"]["nll"] for r in sd["archs"][arch]["inits"]]) for sd in seeds_d])
                    auroc = np.array([np.mean([r["metrics_full"]["auroc"] for r in sd["archs"][arch]["inits"]]) for sd in seeds_d])
                    rec = np.array([np.mean([r["metrics_full"]["positive_recall"] for r in sd["archs"][arch]["inits"]]) for sd in seeds_d])
                    entry: dict[str, np.ndarray] = {"nll": nll, "auroc": auroc, "rec": rec}
                    if arch in c.INTERACTION_ARCHS:
                        entry["L_D1"] = np.array([np.mean([r["L_D1"] for r in sd["archs"][arch]["inits"]]) for sd in seeds_d])
                        entry["L_D2"] = np.array([np.mean([r["L_D2"] for r in sd["archs"][arch]["inits"]]) for sd in seeds_d])
                    out[(sp, b, reg, arch)] = entry
    return out


def main() -> None:
    t0 = time.time()
    hist_stage = c.HIST_A2S7D_STAGE
    t2 = _load_t2_by_seed(hist_stage)
    t3 = _load_t3_by_seed(hist_stage)
    hist_rec = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7D_SCIENTIFIC_RESULTS_RECEIPT.json")

    # 1. Task 2 multiplicity audit (M=24 historical vs M=72 actual reported contrasts)
    t2_changes = []
    t2_rows = []
    max_t2_diff = 0.0
    for row in hist_rec["task2"]["contrasts"]:
        sp = row["space"]
        b = int(row["budget"])
        mdl = row["model"]
        ref = row["ref"]
        # Find keys
        ka = next(k for k in t2 if k[0] == sp and k[3] == mdl and (k[1] == b or k[1] == 0))
        kr = next(k for k in t2 if k[0] == sp and k[3] == ref and (k[1] == b or k[1] == 0))
        u = t2[kr] - t2[ka]
        r24 = _ci_row(u, 24)
        r72 = _ci_row(u, 72)
        max_t2_diff = max(max_t2_diff, abs(r24["mean"] - row["mean"]))
        changed = (r24["practical_pos_supported"] != r72["practical_pos_supported"]
                   or r24["stat_pos"] != r72["stat_pos"]
                   or r24["stat_neg"] != r72["stat_neg"])
        entry = {"contrast": row["contrast"], "space": sp, "budget": b, "M24": r24, "M72": r72, "changed": changed}
        t2_rows.append(entry)
        if changed:
            t2_changes.append(entry)

    # 2. Task 3 utility multiplicity audit (M=24 historical vs M=48 actual rows)
    t3_util_rows = []
    t3_util_changes = []
    for sp in c.SPACES:
        for b in c.BUDGETS:
            for reg in c.REGIMES:
                add_nll = t3[(sp, b, reg, "ADD")]["nll"]
                for arch in c.INTERACTION_ARCHS:
                    u = add_nll - t3[(sp, b, reg, arch)]["nll"]
                    r24 = _ci_row(u, 24)
                    r48 = _ci_row(u, 48)
                    changed = (r24["practical_pos_supported"] != r48["practical_pos_supported"]
                               or r24["stat_pos"] != r48["stat_pos"]
                               or r24["margin_excl_pos"] != r48["margin_excl_pos"])
                    # Also compare against PREV, U1, U2
                    prev_u = _ci_row(t2[(sp, b, "BASE", "PREV")] - t3[(sp, b, reg, arch)]["nll"], 48)
                    u1_u = _ci_row(t3[(sp, b, reg, "U1")]["nll"] - t3[(sp, b, reg, arch)]["nll"], 48)
                    u2_u = _ci_row(t3[(sp, b, reg, "U2")]["nll"] - t3[(sp, b, reg, arch)]["nll"], 48)
                    entry = {
                        "space": sp, "budget": b, "regime": reg, "arch": arch,
                        "M24": r24, "M48": r48, "changed": changed,
                        "vs_PREV_M48": prev_u, "vs_U1_M48": u1_u, "vs_U2_M48": u2_u,
                    }
                    t3_util_rows.append(entry)
                    if changed:
                        t3_util_changes.append(entry)

    # 3. Task 3 EMAP multiplicity audit (M=48 historical vs M=96 separate vs M=192 combined)
    t3_emap_rows = []
    t3_emap_changes = []
    for sp in c.SPACES:
        for b in c.BUDGETS:
            for reg in c.REGIMES:
                add_nll = t3[(sp, b, reg, "ADD")]["nll"]
                for arch in c.INTERACTION_ARCHS:
                    u = add_nll - t3[(sp, b, reg, arch)]["nll"]
                    l1 = t3[(sp, b, reg, arch)]["L_D1"]
                    l2 = t3[(sp, b, reg, arch)]["L_D2"]
                    g1 = l1 - u
                    g2 = l2 - u
                    l1_48, l1_96, l1_192 = _ci_row(l1, 48), _ci_row(l1, 96), _ci_row(l1, 192)
                    l2_48, l2_96, l2_192 = _ci_row(l2, 48), _ci_row(l2, 96), _ci_row(l2, 192)
                    g1_48, g1_96, g1_192 = _ci_row(g1, 48), _ci_row(g1, 96), _ci_row(g1, 192)
                    u_24, u_48 = _ci_row(u, 24), _ci_row(u, 48)
                    # Joint positive utility & reliance under M=24/48 vs M=48/96 vs M=48/192
                    j_hist = bool(u_24["practical_pos_supported"] and l1_48["practical_pos_supported"])
                    j_sep = bool(u_48["practical_pos_supported"] and l1_96["practical_pos_supported"])
                    j_comb = bool(u_48["practical_pos_supported"] and l1_192["practical_pos_supported"])
                    changed = (
                        l1_48["practical_pos_supported"] != l1_96["practical_pos_supported"]
                        or l1_48["practical_pos_supported"] != l1_192["practical_pos_supported"]
                        or l2_48["practical_pos_supported"] != l2_192["practical_pos_supported"]
                        or g1_48["practical_pos_supported"] != g1_192["practical_pos_supported"]
                        or j_hist != j_sep or j_hist != j_comb
                    )
                    entry = {
                        "space": sp, "budget": b, "regime": reg, "arch": arch,
                        "L_D1": {"M48": l1_48, "M96": l1_96, "M192": l1_192},
                        "L_D2": {"M48": l2_48, "M96": l2_96, "M192": l2_192},
                        "G_D1": {"M48": g1_48, "M96": g1_96, "M192": g1_192},
                        "joint_pos_U_and_L_D1": {"hist_24_48": j_hist, "sep_48_96": j_sep, "comb_48_192": j_comb},
                        "changed": changed,
                    }
                    t3_emap_rows.append(entry)
                    if changed:
                        t3_emap_changes.append(entry)

    # 4. Retrospective direct contrasts: E_BILINEAR vs expressive neural models at matched d32
    retro_ebilin = []
    for b in c.BUDGETS:
        eb = t2[("d32", b, "E", "E_BILINEAR")]
        for reg in c.REGIMES:
            for arch in c.INTERACTION_ARCHS:
                nn_nll = t3[("d32", b, reg, arch)]["nll"]
                # Positive = E_BILINEAR has LOWER NLL (beats neural model)
                diff = nn_nll - eb
                retro_ebilin.append({
                    "budget": b, "regime": reg, "arch": arch,
                    "definition": "NLL(neural) - NLL(E_BILINEAR) (>0 favors E_BILINEAR)",
                    **_ci_row(diff, 24),
                })

    # Summary counts
    summary = {
        "task2_total_contrasts": len(t2_rows),
        "task2_changed_M24_to_M72": len(t2_changes),
        "task2_reconstruction_max_abs_err": max_t2_diff,
        "task3_util_total": len(t3_util_rows),
        "task3_util_pos_M24": sum(1 for r in t3_util_rows if r["M24"]["practical_pos_supported"]),
        "task3_util_pos_M48": sum(1 for r in t3_util_rows if r["M48"]["practical_pos_supported"]),
        "task3_util_changed_M24_to_M48": len(t3_util_changes),
        "task3_util_vs_PREV_pos_M48": sum(1 for r in t3_util_rows if r["vs_PREV_M48"]["practical_pos_supported"]),
        "task3_emap_total": len(t3_emap_rows),
        "task3_emap_L1_pos_M48": sum(1 for r in t3_emap_rows if r["L_D1"]["M48"]["practical_pos_supported"]),
        "task3_emap_L1_pos_M96": sum(1 for r in t3_emap_rows if r["L_D1"]["M96"]["practical_pos_supported"]),
        "task3_emap_L1_pos_M192": sum(1 for r in t3_emap_rows if r["L_D1"]["M192"]["practical_pos_supported"]),
        "task3_joint_pos_hist": sum(1 for r in t3_emap_rows if r["joint_pos_U_and_L_D1"]["hist_24_48"]),
        "task3_joint_pos_sep": sum(1 for r in t3_emap_rows if r["joint_pos_U_and_L_D1"]["sep_48_96"]),
        "task3_joint_pos_comb": sum(1 for r in t3_emap_rows if r["joint_pos_U_and_L_D1"]["comb_48_192"]),
        "task3_emap_changed": len(t3_emap_changes),
    }

    receipt = {
        "schema_version": "paper_a_a2s7dr_task1_inference_v1",
        "status": "A2S7DR_TASK1_INFERENCE_AUDITED",
        "date": "2026-12-24",
        "summary": summary,
        "task2_changes": t2_changes,
        "task3_util_changes": t3_util_changes,
        "task3_emap_changes": t3_emap_changes,
        "task3_util_rows": t3_util_rows,
        "task3_emap_rows": t3_emap_rows,
        "retro_e_bilinear_vs_neural_d32": retro_ebilin,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S7DR_TASK1_INFERENCE_AUDIT_RECEIPT.json", receipt)
    print(json.dumps({"summary": summary, "elapsed_s": receipt["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()
