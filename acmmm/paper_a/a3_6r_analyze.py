"""A3-6R CPU-only statistical analysis and decision receipts (Gate 3 and Gate 4).

Reads saved private npz artifacts only; never runs training.
All contrast directions, multiplicities and decision rules are fixed by
A3_6R_FROZEN_PROTOCOL.json + A3_6R_ANALYSIS_ADDENDUM_PREOUTCOME.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from scipy.special import logsumexp
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(WORKTREE, "acmmm/paper_a") not in sys.path:
    sys.path.insert(0, os.path.join(WORKTREE, "acmmm/paper_a"))
import a3_6r_common as COM  # noqa: E402

P = os.path.join(WORKTREE, "acmmm/paper_a")
RECEIPTS = os.path.join(P, "receipts")
STAGE = COM.A36R_STAGE
G3_RUNS = os.path.join(STAGE, "gate3", "runs")
G4_NEW = os.path.join(STAGE, "gate4", "new")
G4_PARITY = os.path.join(STAGE, "gate4", "parity")
A34R_NOISE = os.path.join(COM.A34R_STAGE, "g3_noise")

SEEDS = COM.SEEDS
MAPPINGS_COMM = COM.MAPPINGS_COMM
MAPPINGS_CREMAD = COM.MAPPINGS_CREMAD
TASKS = COM.TASKS
HIST_ARMS = ("VANILLA", "MSCR_FULL", "INTACT_L2")
NEW_ARMS = ("MSCR_UNGATED", "MSCR_RELEASED", "MSCR_EXT", "L2_FUSION_EP", "L2_FUSION_ALL")
ALL_ARMS = HIST_ARMS + NEW_ARMS
SPEAKERS = ["1006", "1007", "1012", "1018", "1032", "1038", "1042", "1044",
            "1047", "1072", "1078", "1084", "1085", "1086"]
MARGIN = 0.01


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stats_vec(vals, m_bonf: int = 1, margin: float = MARGIN) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64).reshape(-1)
    n = int(a.size); df = n - 1
    mean = float(np.mean(a)); sd = float(np.std(a, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    if se > 0.0:
        t_abs = abs(mean / se)
        p_two = float(2.0 * (1.0 - student_t.cdf(t_abs, df=df)))
        p_two_bonf = float(min(1.0, m_bonf * p_two))
        p_lo = float(1.0 - student_t.cdf((mean + margin) / se, df=df))
        p_hi = float(student_t.cdf((mean - margin) / se, df=df))
        p_noninf_bonf = float(min(1.0, m_bonf * p_lo))
        tost_p_bonf = float(min(1.0, m_bonf * max(p_lo, p_hi)))
        tc_b = float(student_t.ppf(1.0 - 0.05 / (2.0 * m_bonf), df=df))
        tc_n = float(student_t.ppf(0.975, df=df))
        ci_b = [mean - tc_b * se, mean + tc_b * se]
        ci_n = [mean - tc_n * se, mean + tc_n * se]
    else:
        p_two_bonf = 0.0 if abs(mean) > 0 else 1.0
        p_noninf_bonf = 0.0 if mean > -margin else 1.0
        tost_p_bonf = 0.0 if abs(mean) < margin else 1.0
        ci_b = [mean, mean]; ci_n = [mean, mean]
    return {
        "n": n, "df": df, "mean": mean, "sd": sd, "se": se,
        "ci95_bonf": ci_b, "ci95_nominal": ci_n,
        "p_two_bonf": p_two_bonf, "p_noninf_bonf": p_noninf_bonf,
        "tost_p_bonf": tost_p_bonf, "equiv_bonf": bool(tost_p_bonf < 0.05),
        "unit_values": [float(x) for x in a],
    }


# ---------------------------------------------------------------------- Gate 3
_G3_CACHE: dict[Any, np.ndarray] | None = None


def _crema_speaker_nll(logits, y, sp, temp, cal: bool) -> np.ndarray:
    le = logits.astype(np.float64)
    if cal:
        le = le / float(temp)
    nll = logsumexp(le, axis=1) - le[np.arange(len(y)), y]
    out = []
    for k in SPEAKERS:
        m = (sp == k)
        out.append(float(np.mean(nll[m])))
    return np.asarray(out, dtype=np.float64)


def _load_g3_arrays():
    global _G3_CACHE
    if _G3_CACHE is not None:
        return _G3_CACHE
    cache: dict[Any, np.ndarray] = {}
    comm_budgets = ("B1026", "B8190")
    for arm in ALL_ARMS:
        for task in TASKS:
            # comm shape (5 seeds, 2 mappings)
            for metric in ("raw_nll", "cal_nll"):
                for budget in comm_budgets:
                    arr = np.zeros((5, 2), dtype=np.float64)
                    for si, seed in enumerate(SEEDS):
                        for mi, mp in enumerate(MAPPINGS_COMM):
                            if arm in HIST_ARMS:
                                fp = os.path.join(COM.A35_STAGE, "runs", f"seed{seed}", f"comm_{mp}_{budget}_{task}_{arm}.npz")
                            else:
                                fp = os.path.join(G3_RUNS, f"seed{seed}", f"comm_{mp}_{budget}_{task}_{arm}.npz")
                            z = np.load(fp)
                            le = z["logits_ev"].astype(np.float64); ye = z["y_ev"].astype(np.int64)
                            if metric == "cal_nll":
                                le = le / float(z["temp"])
                            arr[si, mi] = float(np.mean(logsumexp(le, axis=1) - le[np.arange(len(ye)), ye]))
                    cache[("comm", budget, arm, task, metric)] = arr
            # cremad shape (5 seeds, 3 mappings, 14 speakers)
            for metric in ("raw_nll", "cal_nll"):
                arr = np.zeros((5, len(MAPPINGS_CREMAD), len(SPEAKERS)), dtype=np.float64)
                for si, seed in enumerate(SEEDS):
                    for mi, mp in enumerate(MAPPINGS_CREMAD):
                        if arm in HIST_ARMS:
                            fp = os.path.join(COM.A35_STAGE, "runs", f"seed{seed}", f"cremad_{mp}_B_full_{task}_{arm}.npz")
                        else:
                            fp = os.path.join(G3_RUNS, f"seed{seed}", f"cremad_{mp}_B_full_{task}_{arm}.npz")
                        z = np.load(fp)
                        arr[si, mi] = _crema_speaker_nll(z["logits_ev"], z["y_ev"].astype(np.int64),
                                                         z["ev_sp"], float(z["temp"]), metric == "cal_nll")
                cache[("cremad", "B_full", arm, task, metric)] = arr
    _G3_CACHE = cache
    return cache


def unit_nll(dom: str, arm: str, budget: str, task: str, metric: str) -> np.ndarray:
    cache = _load_g3_arrays()
    arr = cache[(dom, budget, arm, task, metric)]
    if dom == "comm":
        return np.mean(arr, axis=1)          # 5 seeds, mappings averaged
    return np.mean(arr, axis=(0, 1))         # 14 speakers, seeds/mappings averaged


def contrast_vec(dom: str, arm: str, ref: str, kind: str, budget: str, metric: str) -> np.ndarray:
    def N(a, t):
        return unit_nll(dom, a, budget, t, metric)
    if kind == "G_B":
        return N(ref, "Task_B") - N(arm, "Task_B")
    if kind == "D":
        return (N(ref, "Task_B") - N(arm, "Task_B")) - (N(ref, "Task_A") - N(arm, "Task_A"))
    if kind == "R_NLL_B":
        return N(ref, "Task_B") - N(arm, "Task_B")
    if kind == "R_D":
        return (N(ref, "Task_B") - N(arm, "Task_B")) - (N(ref, "Task_A") - N(arm, "Task_A"))
    raise ValueError(kind)


def _g3_family_specs():
    specs = []
    for fam, dom, budget, arm, m in (
        ("F1_recovery_ext_comm_B1026_raw", "comm", "B1026", "MSCR_EXT", 4),
        ("F2_recovery_ungated_comm_B1026_raw", "comm", "B1026", "MSCR_UNGATED", 4),
        ("F3_recovery_ext_cremad_Bfull_raw", "cremad", "B_full", "MSCR_EXT", 4),
        ("F4_recovery_ungated_cremad_Bfull_raw", "cremad", "B_full", "MSCR_UNGATED", 4),
        ("F6_released_comm_B1026_raw", "comm", "B1026", "MSCR_RELEASED", 4),
    ):
        refs = [("VANILLA", "G_B"), ("VANILLA", "D"), ("MSCR_FULL", "R_NLL_B"), ("MSCR_FULL", "R_D")]
        specs.append((fam, dom, budget, "raw_nll", m,
                      [(arm, r, k) for r, k in refs], {"MSCR_FULL": "HIST_MSCR"}))
    specs.append(("F5_routing_l2_comm_B1026_raw", "comm", "B1026", "raw_nll", 10, [
        ("L2_FUSION_EP", "VANILLA", "G_B"), ("L2_FUSION_EP", "VANILLA", "D"),
        ("L2_FUSION_ALL", "VANILLA", "G_B"), ("L2_FUSION_ALL", "VANILLA", "D"),
        ("L2_FUSION_EP", "INTACT_L2", "R_NLL_B"), ("L2_FUSION_EP", "INTACT_L2", "R_D"),
        ("L2_FUSION_ALL", "INTACT_L2", "R_NLL_B"), ("L2_FUSION_ALL", "INTACT_L2", "R_D"),
        ("L2_FUSION_ALL", "L2_FUSION_EP", "R_NLL_B"), ("L2_FUSION_ALL", "L2_FUSION_EP", "R_D"),
    ], {"INTACT_L2": "HIST_INTACT_L2"}))
    f7 = []
    for arm in ("MSCR_EXT", "MSCR_UNGATED", "MSCR_RELEASED"):
        f7 += [(arm, "VANILLA", "G_B"), (arm, "VANILLA", "D"),
               (arm, "MSCR_FULL", "R_NLL_B"), (arm, "MSCR_FULL", "R_D")]
    for arm in ("L2_FUSION_EP", "L2_FUSION_ALL"):
        f7 += [(arm, "VANILLA", "G_B"), (arm, "VANILLA", "D"),
               (arm, "INTACT_L2", "R_NLL_B"), (arm, "INTACT_L2", "R_D")]
    specs.append(("F7_secondary_comm_B8190_raw", "comm", "B8190", "raw_nll", 20, f7,
                  {"MSCR_FULL": "HIST_MSCR", "INTACT_L2": "HIST_INTACT_L2"}))
    f8 = []
    for arm in ("MSCR_EXT", "MSCR_UNGATED"):
        f8 += [(arm, "VANILLA", "G_B"), (arm, "VANILLA", "D"),
               (arm, "MSCR_FULL", "R_NLL_B"), (arm, "MSCR_FULL", "R_D")]
    specs.append(("F8_secondary_cremad_Bfull_cal", "cremad", "B_full", "cal_nll", 8, f8,
                  {"MSCR_FULL": "HIST_MSCR"}))
    f9 = []
    for arm in ("L2_FUSION_EP", "L2_FUSION_ALL"):
        for metric in ("raw_nll", "cal_nll"):
            f9 += [(arm, "VANILLA", "G_B", metric), (arm, "INTACT_L2", "R_NLL_B", metric),
                   (arm, "INTACT_L2", "R_D", metric)]
    specs.append(("F9_secondary_l2_cremad_raw_cal", "cremad", "B_full", "raw_nll+cal_nll", 12, f9,
                  {"INTACT_L2": "HIST_INTACT_L2"}))
    return specs


def analyze_gate3() -> dict[str, Any]:
    _load_g3_arrays()
    proto_sha = sha256_file(os.path.join(P, "A3_6R_FROZEN_PROTOCOL.json"))
    add_sha = sha256_file(os.path.join(P, "A3_6R_ANALYSIS_ADDENDUM_PREOUTCOME.json"))
    # counts
    n_new = 0
    missing = []
    selection_groups = defaultdict(lambda: {"epochs": [], "lrs": Counter(), "pens": Counter(),
                                             "scale_ge32": [], "cells": []})
    r7_max_logits_diff = 0.0; r7_mismatch = 0; r7_checked = 0
    for arm in NEW_ARMS:
        for seed in SEEDS:
            for mp in MAPPINGS_COMM:
                for budget in ("B1026", "B8190"):
                    for task in TASKS:
                        fp = os.path.join(G3_RUNS, f"seed{seed}", f"comm_{mp}_{budget}_{task}_{arm}.npz")
                        if not os.path.exists(fp):
                            missing.append(fp); continue
                        n_new += 1
                        z = np.load(fp)
                        grp = selection_groups[(arm, "comm", budget, task)]
                        grp["epochs"].append(int(z["epoch"])); grp["lrs"][str(float(z["lr"]))] += 1
                        grp["pens"][str(float(z["pen"]))] += 1
                        if arm.startswith("MSCR"):
                            grp["scale_ge32"].append(int(bool(z["selected_scale_ge_32"])))
                        grp["cells"].append((seed, mp, budget, task))
                        if arm == "MSCR_EXT":
                            hp = os.path.join(COM.A35_STAGE, "runs", f"seed{seed}",
                                              f"comm_{mp}_{budget}_{task}_MSCR_FULL.npz")
                            hz = np.load(hp)
                            r7_checked += 1
                            r7_max_logits_diff = max(r7_max_logits_diff,
                                                     float(np.max(np.abs(z["logits_ev_r7"].astype(np.float64) - hz["logits_ev"].astype(np.float64)))))
                            if (int(z["epoch_r7"]) != int(hz["epoch"]) or abs(float(z["lr_r7"]) - float(hz["lr"])) > 1e-12
                                    or abs(float(z["pen_r7"]) - float(hz["pen"])) > 1e-12):
                                r7_mismatch += 1
            for mp in MAPPINGS_CREMAD:
                for task in TASKS:
                    fp = os.path.join(G3_RUNS, f"seed{seed}", f"cremad_{mp}_B_full_{task}_{arm}.npz")
                    if not os.path.exists(fp):
                        missing.append(fp); continue
                    n_new += 1
                    z = np.load(fp)
                    grp = selection_groups[(arm, "cremad", "B_full", task)]
                    grp["epochs"].append(int(z["epoch"])); grp["lrs"][str(float(z["lr"]))] += 1
                    grp["pens"][str(float(z["pen"]))] += 1
                    if arm.startswith("MSCR"):
                        grp["scale_ge32"].append(int(bool(z["selected_scale_ge_32"])))
                    grp["cells"].append((seed, mp, "B_full", task))
                    if arm == "MSCR_EXT":
                        hp = os.path.join(COM.A35_STAGE, "runs", f"seed{seed}",
                                          f"cremad_{mp}_B_full_{task}_MSCR_FULL.npz")
                        hz = np.load(hp)
                        r7_checked += 1
                        r7_max_logits_diff = max(r7_max_logits_diff,
                                                 float(np.max(np.abs(z["logits_ev_r7"].astype(np.float64) - hz["logits_ev"].astype(np.float64)))))
                        if (int(z["epoch_r7"]) != int(hz["epoch"]) or abs(float(z["lr_r7"]) - float(hz["lr"])) > 1e-12
                                or abs(float(z["pen_r7"]) - float(hz["pen"])) > 1e-12):
                            r7_mismatch += 1
    specs = _g3_family_specs()
    families: dict[str, Any] = {}
    for fam, dom, budget, metric, m, cons, rename in specs:
        fam_cons = []
        for item in cons:
            if len(item) == 4:
                arm, ref, kind, mtr = item
            else:
                arm, ref, kind = item
                mtr = metric
            v = contrast_vec(dom, arm, ref, kind, budget, mtr)
            s = stats_vec(v, m_bonf=m, margin=MARGIN)
            label = f"{arm} {kind} vs {rename.get(ref, ref)} ({mtr})"
            fam_cons.append({"label": label, "arm": arm, "ref_arm": ref,
                             "ref_label": rename.get(ref, ref), "kind": kind,
                             "metric": mtr, "stats": s})
        families[fam] = {"domain": dom, "budget": budget, "metric": metric,
                         "m_bonf": m, "contrasts": fam_cons}

    def fam_lookup(fam):
        return {c["label"]: c for c in families[fam]["contrasts"]}

    # Calibration check on significant raw recovery contrasts
    raw_rec = []
    for fam in ("F1_recovery_ext_comm_B1026_raw", "F2_recovery_ungated_comm_B1026_raw",
                "F3_recovery_ext_cremad_Bfull_raw", "F4_recovery_ungated_cremad_Bfull_raw"):
        d = families[fam]
        for c in d["contrasts"]:
            if c["kind"] in ("R_NLL_B", "R_D"):
                st = c["stats"]
                if st["mean"] > 0 and st["p_two_bonf"] < 0.05:
                    cv = contrast_vec(d["domain"], c["arm"], c["ref_arm"], c["kind"], d["budget"], "cal_nll")
                    cst = stats_vec(cv, m_bonf=d["m_bonf"], margin=MARGIN)
                    raw_rec.append({"family": fam, "arm": c["arm"], "kind": c["kind"],
                                    "domain": d["domain"], "raw_mean": st["mean"],
                                    "raw_p_two_bonf": st["p_two_bonf"],
                                    "cal_stats": cst})
    if not raw_rec:
        cal_verdict = "CALIBRATION_INCONCLUSIVE"
    elif all((r["cal_stats"]["mean"] > 0 and r["cal_stats"]["p_two_bonf"] < 0.05) for r in raw_rec):
        cal_verdict = "CALIBRATION_ROBUST"
    else:
        cal_verdict = "CALIBRATION_EXPLAINS_RAW_GAIN"
    calibration = {"verdict": cal_verdict, "significant_raw_recovery_contrasts": raw_rec}

    # Gate underutilization decision (F2/F4, MSCR_UNGATED vs HIST_MSCR R_B/R_D)
    ung = []
    for fam in ("F2_recovery_ungated_comm_B1026_raw", "F4_recovery_ungated_cremad_Bfull_raw"):
        d = families[fam]
        for c in d["contrasts"]:
            if c["arm"] == "MSCR_UNGATED" and c["kind"] in ("R_NLL_B", "R_D"):
                ung.append({"family": fam, "domain": d["domain"], "kind": c["kind"], **c["stats"]})
    rec_flag = any(x["mean"] > 0 and x["p_two_bonf"] < 0.05 for x in ung)
    harm_flag = any(x["mean"] < 0 and x["p_two_bonf"] < 0.05 for x in ung)
    equiv_flag = all(x["equiv_bonf"] for x in ung) and len(ung) == 4
    if harm_flag:
        gu_verdict = "GATE_UNDERUTILIZATION_HARMFUL"
    elif rec_flag:
        gu_verdict = "GATE_UNDERUTILIZATION_RECOVERS"
    elif equiv_flag:
        gu_verdict = "GATE_UNDERUTILIZATION_EQUIVALENT_INACTIVE"
    else:
        gu_verdict = "GATE_UNDERUTILIZATION_INCONCLUSIVE"
    gu_decision = {"verdict": gu_verdict, "recovery_flag": bool(rec_flag),
                   "harm_flag": bool(harm_flag), "all_tost_equiv": bool(equiv_flag),
                   "contrasts": ung}

    # Grid limitation decision (F1/F3, MSCR_EXT vs HIST_MSCR R_B/R_D)
    extc = []
    for fam in ("F1_recovery_ext_comm_B1026_raw", "F3_recovery_ext_cremad_Bfull_raw"):
        d = families[fam]
        for c in d["contrasts"]:
            if c["arm"] == "MSCR_EXT" and c["kind"] in ("R_NLL_B", "R_D"):
                extc.append({"family": fam, "domain": d["domain"], "kind": c["kind"], **c["stats"]})
    rec_e = any(x["mean"] > 0 and x["p_two_bonf"] < 0.05 for x in extc)
    harm_e = any(x["mean"] < 0 and x["p_two_bonf"] < 0.05 for x in extc)
    equiv_e = all(x["equiv_bonf"] for x in extc) and len(extc) == 4
    if harm_e:
        gl_verdict = "GRID_LIMITATION_HARMFUL"
    elif rec_e:
        gl_verdict = "GRID_LIMITATION_RECOVERS"
    elif equiv_e:
        gl_verdict = "GRID_LIMITATION_EQUIVALENT_ON_GRID"
    else:
        gl_verdict = "GRID_LIMITATION_INCONCLUSIVE"
    scale_ge32 = {}
    for (arm, dom, budget, task), g in selection_groups.items():
        if arm.startswith("MSCR"):
            scale_ge32[f"{arm}_{dom}_{budget}_{task}"] = float(np.mean(g["scale_ge32"])) if g["scale_ge32"] else None
    grid_decision = {"verdict": gl_verdict, "recovery_flag": bool(rec_e), "harm_flag": bool(harm_e),
                     "all_tost_equiv_R_B_R_D_both_domains": bool(equiv_e),
                     "contrasts": extc,
                     "selected_scale_ge32_frac": scale_ge32,
                     "r7_parity": {"n_checked": r7_checked, "max_logits_diff": r7_max_logits_diff,
                                   "mismatch_count": r7_mismatch,
                                   "expected": 70, "matches_historical_MSCR_FULL": bool(
                                       r7_checked == 70 and r7_mismatch == 0 and r7_max_logits_diff <= 1e-5)}}

    # Routing/schedule decision (F5)
    f5 = families["F5_routing_l2_comm_B1026_raw"]["contrasts"]
    sig_f5 = [{"label": c["label"], "mean": c["stats"]["mean"], "ci95_bonf": c["stats"]["ci95_bonf"],
               "p_two_bonf": c["stats"]["p_two_bonf"]}
              for c in f5 if c["stats"]["p_two_bonf"] < 0.05]
    if sig_f5:
        rs_verdict = "ROUTING_SCHEDULE_EFFECT_SIGNIFICANT"
    elif all(c["stats"]["equiv_bonf"] for c in f5):
        rs_verdict = "TOST_EQUIVALENT_IF_ALL_CORE_CONTRASTS_TOST"
    else:
        rs_verdict = "NO_SIGNIFICANT_ROUTING_SCHEDULE_EFFECT"
    routing_decision = {"verdict": rs_verdict, "significant_contrasts": sig_f5,
                        "all_10_tost_equiv": bool(all(c["stats"]["equiv_bonf"] for c in f5))}

    # Selection diagnostics + optimization degradation groups
    sel_diag = {}
    opt_groups = []
    for (arm, dom, budget, task), g in sorted(selection_groups.items()):
        eps = np.asarray(g["epochs"], dtype=float)
        gp = {"group": f"{arm}_{dom}_{budget}_{task}", "arm": arm, "domain": dom,
              "budget": budget, "task": task, "n": int(eps.size),
              "epoch_mean": float(np.mean(eps)), "epoch_median": float(np.median(eps)),
              "epoch_min": int(eps.min()), "epoch_max": int(eps.max()),
              "epoch1_frac": float(np.mean(eps == 1)),
              "lr_dist": dict(g["lrs"]), "pen_dist": dict(g["pens"]),
              "scale_ge32_frac": (float(np.mean(g["scale_ge32"])) if g["scale_ge32"] else None)}
        sel_diag[gp["group"]] = gp
        is_primary = dom == "comm" and budget == "B1026" or dom == "cremad"
        if is_primary and gp["n"] >= 5:
            gp_opt = {**gp, "primary": True,
                      "triggers_degradation": bool(gp["epoch1_frac"] >= 0.5 or gp["epoch_median"] <= 2.0)}
            opt_groups.append(gp_opt)
    # historical A3-5 primary groups too
    hist_groups = {}
    for arm in HIST_ARMS:
        for dom, budget, mappings in (("comm", "B1026", MAPPINGS_COMM), ("cremad", "B_full", MAPPINGS_CREMAD)):
            for task in TASKS:
                eps = []
                for seed in SEEDS:
                    for mp in mappings:
                        fp = os.path.join(COM.A35_STAGE, "runs", f"seed{seed}", f"{dom}_{mp}_{budget}_{task}_{arm}.npz")
                        z = np.load(fp); eps.append(int(z["epoch"]))
                epsa = np.asarray(eps, dtype=float)
                hg = {"group": f"{arm}_{dom}_{budget}_{task}", "arm": arm, "domain": dom,
                      "budget": budget, "task": task, "n": int(epsa.size),
                      "epoch_mean": float(np.mean(epsa)), "epoch_median": float(np.median(epsa)),
                      "epoch_min": int(epsa.min()), "epoch_max": int(epsa.max()),
                      "epoch1_frac": float(np.mean(epsa == 1)), "primary": True,
                      "triggers_degradation": bool(np.mean(epsa == 1) >= 0.5 or np.median(epsa) <= 2.0)}
                hist_groups[hg["group"]] = hg
                opt_groups.append(hg)
    opt_flag = any(g["triggers_degradation"] for g in opt_groups)
    optimization = {"verdict": "OPTIMIZATION_DEGRADATION_DOCUMENTED" if opt_flag else "NO_OPTIMIZATION_DEGRADATION_THRESHOLD_MET",
                    "flag": bool(opt_flag), "groups": opt_groups,
                    "threshold": "epoch1_frac>=0.5 or median_epoch<=2 in any primary task/condition group (n>=5); descriptive"}

    status = ("A3_6R_GATE3_RECOVERY_VERIFIED"
              if (n_new == 350 and not missing and r7_checked == 70 and r7_mismatch == 0
                  and r7_max_logits_diff <= 1e-5)
              else "A3_6R_GATE3_RECOVERY_FAILED")
    receipt = {
        "schema_version": "paper_a_a3_6r_gate3_recovery_v1",
        "status": status,
        "protocol_sha256": proto_sha,
        "addendum_sha256": add_sha,
        "counts": {"new_files": n_new, "expected_new_files": 350,
                   "missing": missing, "historical_files_reused": 210,
                   "seed42_weights": 70},
        "families": families,
        "calibration_check": calibration,
        "gate_underutilization_decision": gu_decision,
        "grid_limitation_decision": grid_decision,
        "routing_schedule_decision": routing_decision,
        "optimization_degradation": optimization,
        "selection_diagnostics": sel_diag,
        "historical_selection_diagnostics": hist_groups,
        "exploratory_all_contrasts": {
            "note": "all per-family contrasts above; L2_FUSION D vs VANILLA on cremad raw/cal omitted from F9 12-set reported here unadjusted",
            "L2_FUSION_EP_cremad_D_vs_VANILLA_raw": stats_vec(contrast_vec("cremad", "L2_FUSION_EP", "VANILLA", "D", "B_full", "raw_nll"), 1),
            "L2_FUSION_EP_cremad_D_vs_VANILLA_cal": stats_vec(contrast_vec("cremad", "L2_FUSION_EP", "VANILLA", "D", "B_full", "cal_nll"), 1),
            "L2_FUSION_ALL_cremad_D_vs_VANILLA_raw": stats_vec(contrast_vec("cremad", "L2_FUSION_ALL", "VANILLA", "D", "B_full", "raw_nll"), 1),
            "L2_FUSION_ALL_cremad_D_vs_VANILLA_cal": stats_vec(contrast_vec("cremad", "L2_FUSION_ALL", "VANILLA", "D", "B_full", "cal_nll"), 1),
        },
    }
    out_path = os.path.join(RECEIPTS, "A3_6R_GATE3_RECOVERY_RECEIPT.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True, default=str)
    print(json.dumps({"status": status, "counts": receipt["counts"],
                      "gate_underutilization": gu_verdict, "grid_limitation": gl_verdict,
                      "routing_schedule": rs_verdict, "calibration": cal_verdict,
                      "optimization_degradation": optimization["verdict"],
                      "r7_parity": grid_decision["r7_parity"]}, indent=2))
    return receipt


# ---------------------------------------------------------------------- Gate 4
def _noise_d_arch_from_files(fp_fn, seed, sigma_list):
    """D_arch(sigma) per seed averaged over mappings; raw NLL."""
    vals = []
    for sigma in sigma_list:
        stag = f"s{str(sigma).replace('.', 'p')}"
        per_map = []
        for mp in COM.MAPPINGS_COMM:
            za = np.load(fp_fn(seed, mp, stag, "Task_A", "NL_ADD"))
            zc = np.load(fp_fn(seed, mp, stag, "Task_A", "CONCAT"))
            zb = np.load(fp_fn(seed, mp, stag, "Task_B", "NL_ADD"))
            zd = np.load(fp_fn(seed, mp, stag, "Task_B", "CONCAT"))
            per_map.append((float(zb["raw_nll"]) - float(zd["raw_nll"])) - (float(za["raw_nll"]) - float(zc["raw_nll"])))
        vals.append(float(np.mean(per_map)))
    return np.asarray(vals, dtype=np.float64)


def _slope(sigmas, y):
    s = np.asarray(sigmas, dtype=np.float64); c = s - s.mean()
    return float(np.dot(c, np.asarray(y, dtype=np.float64)) / np.dot(c, c))


def analyze_gate4() -> dict[str, Any]:
    proto_sha = sha256_file(os.path.join(P, "A3_6R_FROZEN_PROTOCOL.json"))
    add_sha = sha256_file(os.path.join(P, "A3_6R_ANALYSIS_ADDENDUM_PREOUTCOME.json"))
    # Historical noise D_arch per seed for all 5 sigmas
    hist_sigmas = [0.0, 0.5, 1.0, 1.5, 2.0]
    def hist_fn(seed, mp, stag, task, model):
        return os.path.join(A34R_NOISE, f"seed{seed}", f"{mp}_{stag}_{task}_{model}.npz")
    hist_curve = {s: _noise_d_arch_from_files(hist_fn, s, hist_sigmas) for s in SEEDS}
    hist_012 = {s: _noise_d_arch_from_files(hist_fn, s, [0.0, 1.0, 2.0]) for s in SEEDS}
    # New conditions
    new_sigmas = [0.0, 1.0, 2.0]
    conds = ["OCC_SHARED", "IMG_SHARED", "STDVAR"]
    new_curves = {}
    for cond in conds:
        def nfn(seed, mp, stag, task, model, _c=cond):
            return os.path.join(G4_NEW, _c, f"seed{seed}", f"{mp}_{stag}_{task}_{model}.npz")
        new_curves[cond] = {s: _noise_d_arch_from_files(nfn, s, new_sigmas) for s in SEEDS}
    # all curves per seed (seed-level vectors across sigmas)
    cubes = {"HIST": hist_012, **new_curves}
    # seed-level vectors: D(sigma), slope, drop
    vecs = {}
    for cond in ("HIST",) + tuple(conds):
        vecs[cond] = {}
        for idx, sigma in enumerate(new_sigmas):
            vecs[cond][f"D_sigma{sigma}"] = np.asarray([cubes[cond][s][idx] for s in SEEDS])
        vecs[cond]["slope_012"] = np.asarray([_slope(new_sigmas, cubes[cond][s]) for s in SEEDS])
        vecs[cond]["drop_2_0"] = np.asarray([cubes[cond][s][2] - cubes[cond][s][0] for s in SEEDS])
    # summaries (descriptive m=1)
    summaries = {}
    for cond in ("HIST",) + tuple(conds):
        summaries[cond] = {k: stats_vec(v, 1) for k, v in vecs[cond].items()}
    # full 5-sigma historical slope & drop reference
    summaries["HIST"]["slope_full_5sigma"] = stats_vec(
        np.asarray([_slope(hist_sigmas, hist_curve[s]) for s in SEEDS]), 1)
    summaries["HIST"]["drop_2_0_full"] = stats_vec(
        np.asarray([hist_curve[s][4] - hist_curve[s][0] for s in SEEDS]), 1)

    # parity check HIST_REPLAY vs historical A3-4R seed42 sigma {0,1,2}
    parity = {"n_checked": 0, "max_logits_diff": 0.0, "max_raw_nll_diff": 0.0,
              "max_raw_acc_diff": 0.0, "epoch_lr_mismatch": 0, "label_mismatch": 0}
    for mp in COM.MAPPINGS_COMM:
        for sigma in new_sigmas:
            stag = f"s{str(sigma).replace('.', 'p')}"
            for task in TASKS:
                for model in ("NL_ADD", "CONCAT"):
                    fp = os.path.join(G4_PARITY, "seed42", f"{mp}_{stag}_{task}_{model}.npz")
                    hp = hist_fn(42, mp, stag, task, model)
                    hz = np.load(hp)
                    if not os.path.exists(fp):
                        parity["missing"] = parity.get("missing", 0) + 1
                        continue
                    z = np.load(fp); parity["n_checked"] += 1
                    parity["max_logits_diff"] = max(parity["max_logits_diff"],
                                                    float(np.max(np.abs(z["logits_ev"].astype(np.float64) - hz["logits_ev"].astype(np.float64)))))
                    parity["max_raw_nll_diff"] = max(parity["max_raw_nll_diff"],
                                                     abs(float(z["raw_nll"]) - float(hz["raw_nll"])))
                    parity["max_raw_acc_diff"] = max(parity["max_raw_acc_diff"],
                                                     abs(float(z["raw_acc"]) - float(hz["raw_acc"])))
                    if int(z["epoch"]) != int(hz["epoch"]) or abs(float(z["lr"]) - float(hz["lr"])) > 1e-12:
                        parity["epoch_lr_mismatch"] += 1
                    if int(np.sum(z["y_ev"].astype(np.int64) != hz["y_ev"].astype(np.int64))) != 0:
                        parity["label_mismatch"] += 1
    parity["ok"] = bool(parity["n_checked"] == 24 and parity.get("missing", 0) == 0
                        and parity["max_logits_diff"] <= 1e-5 and parity["max_raw_nll_diff"] <= 1e-6
                        and parity["max_raw_acc_diff"] <= 1e-6 and parity["epoch_lr_mismatch"] == 0
                        and parity["label_mismatch"] == 0)
    # counts new files
    n_new = 0; missing = []
    for cond in conds:
        for s in SEEDS:
            for mp in COM.MAPPINGS_COMM:
                for sigma in new_sigmas:
                    stag = f"s{str(sigma).replace('.', 'p')}"
                    for task in TASKS:
                        for model in ("NL_ADD", "CONCAT"):
                            fp = os.path.join(G4_NEW, cond, f"seed{s}", f"{mp}_{stag}_{task}_{model}.npz")
                            if os.path.exists(fp):
                                n_new += 1
                            else:
                                missing.append(fp)

    # F10/F11 families
    def delta(cond_a, cond_b, key):
        return vecs[cond_a][key] - vecs[cond_b][key]
    f10 = []
    for cond in conds:
        for key in ("D_sigma1.0", "D_sigma2.0", "slope_012"):
            f10.append({"label": f"{cond} - HIST delta_{key}", "cond": cond, "ref": "HIST",
                        "key": key, "stats": stats_vec(delta(cond, "HIST", key), 9)})
    f11 = []
    for cond in ("IMG_SHARED", "STDVAR"):
        for key in ("D_sigma1.0", "D_sigma2.0", "slope_012"):
            f11.append({"label": f"{cond} - OCC_SHARED delta_{key}", "cond": cond, "ref": "OCC_SHARED",
                        "key": key, "stats": stats_vec(delta(cond, "OCC_SHARED", key), 6)})
    families = {
        "F10_noise_conditions": {"m_bonf": 9, "contrasts": f10},
        "F11_noise_semantics": {"m_bonf": 6, "contrasts": f11},
    }

    # accuracy & optimization summaries
    def group_stats(fp_fn, cond_tag):
        out = {}
        for task in TASKS:
            for model in ("NL_ADD", "CONCAT"):
                for sigma in new_sigmas:
                    if cond_tag == "HIST" and sigma not in (0.0, 1.0, 2.0):
                        continue
                    stag = f"s{str(sigma).replace('.', 'p')}"
                    accs = []; epochs = []; lrs = Counter(); gaps = []; val_accs = []
                    for s in SEEDS:
                        for mp in COM.MAPPINGS_COMM:
                            fp = fp_fn(s, mp, stag, task, model)
                            if not os.path.exists(fp):
                                continue
                            z = np.load(fp)
                            accs.append(float(z["raw_acc"])); epochs.append(int(z["epoch"]))
                            lrs[str(float(z["lr"]))] += 1
                            if "history_json" in z.files:
                                hist = json.loads(str(z["history_json"]))
                                ep_i = int(z["epoch"]) - 1
                                if 0 <= ep_i < len(hist):
                                    gaps.append(hist[ep_i]["val_sel_nll"] - hist[ep_i]["train_nll"])
                                    val_accs.append(hist[ep_i]["val_sel_acc"])
                            else:
                                # historical files have no train curves
                                pass
                    key = f"Task={task}|Model={model}|sigma={sigma}"
                    out[key] = {
                        "n": len(accs), "mean_raw_acc": float(np.mean(accs)) if accs else None,
                        "mean_epoch": float(np.mean(epochs)) if epochs else None,
                        "median_epoch": float(np.median(epochs)) if epochs else None,
                        "epoch1_frac": float(np.mean(np.asarray(epochs) == 1)) if epochs else None,
                        "lr_dist": dict(lrs),
                        "mean_train_val_nll_gap": float(np.mean(gaps)) if gaps else None,
                        "mean_val_sel_acc": float(np.mean(val_accs)) if val_accs else None,
                    }
        return out
    opt = {}
    for cond in ("HIST",) + tuple(conds):
        if cond == "HIST":
            def hfp(s, mp, stag, task, model):
                return os.path.join(A34R_NOISE, f"seed{s}", f"{mp}_{stag}_{task}_{model}.npz")
            opt["HIST"] = group_stats(hfp, "HIST")
        else:
            def nfp(s, mp, stag, task, model, _c=cond):
                return os.path.join(G4_NEW, _c, f"seed{s}", f"{mp}_{stag}_{task}_{model}.npz")
            opt[cond] = group_stats(nfp, cond)

    # decision criteria
    def atten_holds(cond):
        d0 = summaries[cond]["D_sigma0.0"]
        sl = summaries[cond]["slope_012"]
        return bool(d0["mean"] > 0 and d0["ci95_nominal"][0] > 0
                    and sl["mean"] < 0 and sl["ci95_nominal"][1] < 0)
    atten_occ = atten_holds("OCC_SHARED"); atten_hist = atten_holds("HIST")
    var_infl = any((c["cond"] == "STDVAR" and c["key"] in ("D_sigma2.0", "slope_012")
                    and c["stats"]["mean"] > 0 and c["stats"]["p_two_bonf"] < 0.05)
                   for c in f10 + f11)
    img_diff = any((c["cond"] == "IMG_SHARED" and c["ref"] == "OCC_SHARED"
                    and c["stats"]["p_two_bonf"] < 0.05) for c in f11)
    attenuation = {
        "ATTENUATION_PERSISTS": bool(atten_occ and atten_hist),
        "OCC_SHARED_attenuation_holds": atten_occ,
        "HIST_attenuation_holds": atten_hist,
        "VARIANCE_INFLATION_CONTRIBUTES": bool(var_infl),
        "IMAGE_SEMANTICS_DIFFER": bool(img_diff),
        "verdict": ("ATTENUATION_PERSISTS" if (atten_occ and atten_hist) else "ATTENUATION_NOT_ESTABLISHED_AS_FROZEN")
                   + (";VARIANCE_INFLATION_CONTRIBUTES" if var_infl else "")
                   + (";IMAGE_SEMANTICS_DIFFER" if img_diff else "")
                   + ("" if (atten_occ and atten_hist or var_infl or img_diff) else ";NOISE_SENSITIVITY_INCONCLUSIVE"),
    }
    status = ("A3_6R_GATE4_NOISE_VERIFIED"
              if (parity["ok"] and n_new == 360 and not missing)
              else "A3_6R_GATE4_NOISE_FAILED")
    receipt = {
        "schema_version": "paper_a_a3_6r_gate4_noise_v1",
        "status": status,
        "protocol_sha256": proto_sha,
        "addendum_sha256": add_sha,
        "counts": {"parity_files_checked": parity["n_checked"], "parity_expected": 24,
                   "new_files": n_new, "new_expected": 360, "missing": missing},
        "parity_HIST_REPLAY": parity,
        "per_seed_curves": {c: {str(s): [float(x) for x in cubes[c][s]] for s in SEEDS}
                            for c in ("HIST",) + tuple(conds)},
        "historical_full_5sigma_curves": {str(s): [float(x) for x in hist_curve[s]] for s in SEEDS},
        "summaries": summaries,
        "families": families,
        "accuracy_and_optimization": opt,
        "attenuation_decision": attenuation,
    }
    out_path = os.path.join(RECEIPTS, "A3_6R_GATE4_NOISE_RECEIPT.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True, default=str)
    print(json.dumps({"status": status, "parity_ok": parity["ok"],
                      "counts": receipt["counts"], "attenuation": attenuation}, indent=2))
    return receipt


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("3", "all"):
        analyze_gate3()
    if which in ("4", "all"):
        analyze_gate4()
