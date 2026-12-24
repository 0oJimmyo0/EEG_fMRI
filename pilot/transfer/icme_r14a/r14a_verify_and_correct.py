#!/usr/bin/env python3
"""ICME-R14A Tasks A1, A2, A3: Ranking orientation corrections, strict both-readout
reversal thresholds, leave-one-seed-out J, full 6-secondary & control verification.

Strictly retrospective on frozen R13B/C/D caches. Zero modifications to prior artifacts.
"""
from __future__ import annotations

import itertools
import json
import math
import pathlib
import re
import sys
import time
from typing import Any

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
for _d in (
    str(WT / "pilot/transfer/icme_r13b"),
    str(WT / "pilot/transfer/icme_r13c"),
    str(WT / "pilot/transfer/p6/p6a1"),
    str(WT / "pilot/transfer/p6/p6b1"),
    str(WT / "pilot/transfer/icme_r13a"),
):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import r13b_common as c  # noqa: E402
import r13c_task1_expanded_replay as t1_indep  # noqa: E402

OUT_DIR = HERE / "results"
ARMS = ("A", "H", "C", "R100")
REPS = ("C1", "C2", "F1", "F2", "R1_mean", "R2_mean")
SEEDS = (11, 23, 47, 89, 137)
EPSILONS = (0.0005, 0.001, 0.002, 0.005)


def load_rep_nmse_r(ds: str, budget: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Returns (nmse_map, r_map, seed_nmse_map) from frozen R13B checkpoints."""
    ck = c.PRIV_R13B / ds / "checkpoints" / budget / "orig"
    nm, rr, s_nm = {}, {}, {}
    for rep in ("C1", "C2", "F1", "F2"):
        with np.load(ck / f"{rep}.npz") as z:
            pm = z["part_metrics"][:, :4, :, :]
            nm[rep] = pm[..., 0]
            rr[rep] = pm[..., 9]
    for arch in ("R1", "R2"):
        nlist, rlist = [], []
        for s in SEEDS:
            with np.load(ck / f"{arch}_seed{s}.npz") as z:
                pm = z["part_metrics"][:, :4, :, :]
                s_nm[f"{arch}_seed{s}"] = pm[..., 0]
                nlist.append(pm[..., 0])
                rlist.append(pm[..., 9])
        nm[f"{arch}_mean"] = np.mean(nlist, axis=0)
        rr[f"{arch}_mean"] = np.mean(rlist, axis=0)
    return nm, rr, s_nm


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(20261223)
    B_boot = 10000
    checks: list[dict[str, Any]] = []
    def rec(name: str, ok: bool, detail=None) -> None:
        checks.append({"name": name, "pass": bool(ok), "detail": detail})
        if not ok:
            print(f"FAIL: {name} {detail}")

    configs = [
        ("ds003768", "B270", 2),
        ("ds003768", "B180", 2),
        ("ds002725", "B360", 1),
        ("ds002725", "B180", 1),
    ]
    exp_greatest_G_AC = {
        "ds003768_B270": ("F1", "F2"),
        "ds003768_B180": ("R2_mean", "R2_mean"),
        "ds002725_B360": ("R1_mean", "F1"),
        "ds002725_B180": ("F2", "F1"),
    }
    exp_strict_002 = {
        "ds003768_B270": 0,
        "ds003768_B180": 0,
        "ds002725_B360": 0,
        "ds002725_B180": 1,
    }

    a1_out: dict[str, Any] = {}
    a2_out: dict[str, Any] = {}
    a3_loso_J: dict[str, Any] = {}

    for ds, budget, hi_idx in configs:
        key = f"{ds}_{budget}"
        nm, rr, s_nm = load_rep_nmse_r(ds, budget)
        n_eval = nm["F1"].shape[2]
        G_mat = np.stack([[nm[r][0, ai] - nm[r][hi_idx, ai] for r in REPS] for ai in range(4)], axis=0)  # (4, 6, n_eval)
        g_mean = G_mat.mean(axis=2)
        abs_nmse = np.stack([[nm[r][0, ai].mean() for r in REPS] for ai in range(4)], axis=0)
        abs_r = np.stack([[rr[r][0, ai].mean() for r in REPS] for ai in range(4)], axis=0)

        # ---- Task A1: Corrected ranking orientations ----
        boot_idx = rng.integers(0, n_eval, size=(B_boot, n_eval))
        orientations = {}
        for ai, arm in enumerate(ARMS):
            desc_G = [REPS[i] for i in np.argsort(-g_mean[ai])]
            asc_G = [REPS[i] for i in np.argsort(g_mean[ai])]
            asc_nmse = [REPS[i] for i in np.argsort(abs_nmse[ai])]
            desc_r = [REPS[i] for i in np.argsort(-abs_r[ai])]
            # Bootstrap top-rank probs (greatest G = argmax, greatest N3 pref = argmin)
            bm = G_mat[ai][:, boot_idx].mean(axis=2)
            top_max_prob = {REPS[k]: float(np.mean(np.argmax(bm, axis=0) == k)) for k in range(6)}
            top_min_prob = {REPS[k]: float(np.mean(np.argmin(bm, axis=0) == k)) for k in range(6)}
            loo_max = [REPS[int(np.argmax(np.delete(G_mat[ai], e, axis=1).mean(axis=1)))] for e in range(n_eval)]
            loo_min = [REPS[int(np.argmin(np.delete(G_mat[ai], e, axis=1).mean(axis=1)))] for e in range(n_eval)]
            orientations[arm] = {
                "greatest_diversity_gain_desc_G": desc_G,
                "greatest_N3_preference_asc_G": asc_G,
                "best_abs_NMSE_N3_asc": asc_nmse,
                "best_Pearson_r_N3_desc": desc_r,
                "boot_prob_greatest_G_argmax": top_max_prob,
                "boot_prob_greatest_N3_pref_argmin": top_min_prob,
                "loo_greatest_G_counts": {r: loo_max.count(r) for r in set(loo_max)},
                "loo_greatest_N3_pref_counts": {r: loo_min.count(r) for r in set(loo_min)},
            }
        got_ac = (orientations["A"]["greatest_diversity_gain_desc_G"][0], orientations["C"]["greatest_diversity_gain_desc_G"][0])
        rec(f"A1_anchor_greatest_G_{key}", got_ac == exp_greatest_G_AC[key], {"expected": exp_greatest_G_AC[key], "observed": got_ac})

        # Verify Kendall/Spearman/reversal invariance under simultaneous negation (-G)
        tau_pos = float(stats.kendalltau(g_mean[0], g_mean[2], variant="b").statistic)
        tau_neg = float(stats.kendalltau(-g_mean[0], -g_mean[2], variant="b").statistic)
        rho_pos = float(stats.spearmanr(g_mean[0], g_mean[2]).statistic)
        rho_neg = float(stats.spearmanr(-g_mean[0], -g_mean[2]).statistic)
        rev_pos = sum(1 for i, j in itertools.combinations(range(6), 2) if (g_mean[0, i] - g_mean[0, j]) * (g_mean[2, i] - g_mean[2, j]) < 0)
        rev_neg = sum(1 for i, j in itertools.combinations(range(6), 2) if (-g_mean[0, i] + g_mean[0, j]) * (-g_mean[2, i] + g_mean[2, j]) < 0)
        rec(f"A1_negation_invariance_{key}", abs(tau_pos - tau_neg) <= 1e-14 and abs(rho_pos - rho_neg) <= 1e-14 and rev_pos == rev_neg, {"tau_b": tau_pos, "rho": rho_pos, "revs": rev_pos})
        a1_out[key] = {"orientations": orientations, "A_vs_C_tau_b": tau_pos, "A_vs_C_rho": rho_pos, "A_vs_C_reversals": rev_pos}

        # ---- Task A2: Strict both-readout magnitude sensitivity vs OR threshold ----
        revs_detail = []
        for i, j in itertools.combinations(range(6), 2):
            dA = float(g_mean[0, i] - g_mean[0, j])
            dC = float(g_mean[2, i] - g_mean[2, j])
            if dA * dC < 0:
                revs_detail.append({
                    "rep_i": REPS[i], "rep_j": REPS[j],
                    "diff_A": dA, "diff_C": dC,
                    "min_abs": min(abs(dA), abs(dC)),
                    "max_abs": max(abs(dA), abs(dC)),
                })
        or_counts = {str(e): sum(1 for r in revs_detail if r["max_abs"] >= e) for e in EPSILONS}
        both_counts = {str(e): sum(1 for r in revs_detail if r["min_abs"] >= e) for e in EPSILONS}
        rec(f"A2_strict_002_anchor_{key}", both_counts["0.002"] == exp_strict_002[key], {"expected": exp_strict_002[key], "observed": both_counts["0.002"], "or_002": or_counts["0.002"]})
        a2_out[key] = {"total_reversals": len(revs_detail), "or_threshold_counts": or_counts, "both_readout_strict_counts": both_counts, "reversals": revs_detail}

        # ---- Task A3a: Leave-one-random-seed-out J statistics ----
        loso_ds = {}
        for target_rep, arch in (("F1", "R1"), ("F2", "R2")):
            loso_ds[f"{target_rep}_vs_{arch}"] = {}
            for ai, arm in enumerate(ARMS):
                g_t = nm[target_rep][0, ai] - nm[target_rep][hi_idx, ai]
                g_seeds = {s: (s_nm[f"{arch}_seed{s}"][0, ai] - s_nm[f"{arch}_seed{s}"][hi_idx, ai]) for s in SEEDS}
                full_j = g_t - np.mean(list(g_seeds.values()), axis=0)
                full_m = float(np.mean(full_j))
                dropped = {}
                for drop_s in SEEDS:
                    rem = [g_seeds[s] for s in SEEDS if s != drop_s]
                    j_loo = g_t - np.mean(rem, axis=0)
                    tr = stats.ttest_1samp(j_loo, 0.0)
                    dropped[f"drop_{drop_s}"] = {"mean": float(np.mean(j_loo)), "t_p": float(tr.pvalue), "same_sign_as_full": bool(np.mean(j_loo) * full_m > 0)}
                loso_ds[f"{target_rep}_vs_{arch}"][arm] = {"full_5seed_mean": full_m, "leave_one_seed_out": dropped}
        a3_loso_J[key] = loso_ds

    # ---- Task A3b: Reconstruct ALL 6 R13B primary-family secondary participant vectors & Holm ----
    pub_b270 = json.loads((WT / "pilot/transfer/icme_r13b/results/ds003768_B270_summary.json").read_text())
    nm68, _, s_nm68 = load_rep_nmse_r("ds003768", "B270")
    def G68(rep_nm: np.ndarray, ai: int) -> np.ndarray:
        return rep_nm[0, ai] - rep_nm[2, ai]
    r1_m_A = np.mean([G68(s_nm68[f"R1_seed{s}"], 0) for s in SEEDS], axis=0)
    r2_m_A = np.mean([G68(s_nm68[f"R2_seed{s}"], 0) for s in SEEDS], axis=0)
    sec_vecs = {
        "I_A_F1_vs_C1": G68(nm68["F1"], 0) - G68(nm68["C1"], 0),
        "I_C_F1_vs_C1": G68(nm68["F1"], 2) - G68(nm68["C1"], 2),
        "I_A_F2_vs_C1": G68(nm68["F2"], 0) - G68(nm68["C1"], 0),
        "I_A_F1_vs_C2": G68(nm68["F1"], 0) - G68(nm68["C2"], 0),
        "J_A_F1_vs_R1_mean": G68(nm68["F1"], 0) - r1_m_A,
        "J_A_F2_vs_R2_mean": G68(nm68["F2"], 0) - r2_m_A,
    }
    raw_p_re = {k: float(stats.ttest_1samp(v, 0.0).pvalue) for k, v in sec_vecs.items()}
    holm_re = c.holm_adjust(raw_p_re)
    max_sec_mean_diff = max(abs(float(np.mean(sec_vecs[k])) - pub_b270["holm_secondary_family"][k]["mean"]) for k in sec_vecs)
    max_sec_p_diff = max(abs(raw_p_re[k] - pub_b270["holm_secondary_family"][k]["t_p_two_sided"]) for k in sec_vecs)
    max_sec_h_diff = max(abs(holm_re[k] - pub_b270["holm_secondary_family"][k]["holm_p_two_sided"]) for k in sec_vecs)
    rec("A3_all6_secondaries_and_holm_exact", max(max_sec_mean_diff, max_sec_p_diff, max_sec_h_diff) <= 1e-13,
        {"max_mean_diff": max_sec_mean_diff, "max_p_diff": max_sec_p_diff, "max_holm_diff": max_sec_h_diff})

    # ---- Task A3c: Independently verify ds003768 B270 shift & mismatch controls against stored R13B numeric values ----
    roles = json.loads((c.PRIV_R13A / "manifests/r13a_roles_private.json").read_text())
    alloc = json.loads((c.PRIV_R13A / "manifests/r13a_allocations_private.json").read_text())
    r68 = roles["ds003768"]
    ev68 = sorted(r68["untouched_eval_ids"])
    t68 = t1_indep.indep_load_targets("ds003768", r68, "B270")
    feats68 = {rep: t1_indep.indep_load_feats("ds003768", r68, rep, "B270") for rep in ("F1", "C1")}
    u0 = alloc["ds003768"]["B270"]["universes"][0]
    rv0 = np.concatenate([t68[p] for p in sorted(u0["point_to_participant"].values())], axis=0).var(axis=0, ddof=0)
    mm68 = c.participant_mismatch_map(ev68)

    # Compare full R13C energy arrays for ALL 5 controls against stored R13B summary JSONs!
    ctrl_cmp = {}
    with np.load(WT.parent / "runs/icme-r13c-internal/ds003768_B270_energy_arrays_private.npz") as z:
        for cond in ("eval_shift_k30", "eval_shift_k45", "full_shift_k30", "full_shift_k45", "mismatch_derange"):
            arr = z[cond]  # (2, 2, 4, 12, 13)
            ia = float(np.mean((arr[0, 0, 0, :, 0] - arr[0, 1, 0, :, 0]) - (arr[1, 0, 0, :, 0] - arr[1, 1, 0, :, 0])))
            ic = float(np.mean((arr[0, 0, 2, :, 0] - arr[0, 1, 2, :, 0]) - (arr[1, 0, 2, :, 0] - arr[1, 1, 2, :, 0])))
            d_val = ia - ic
            p_ctrl = pub_b270["controls_summary"][cond]
            ctrl_cmp[cond] = {
                "D_diff": abs(d_val - p_ctrl["D_A_minus_C_F1_vs_C1"]["mean"]),
                "I_A_diff": abs(ia - p_ctrl["I_A_F1_vs_C1"]["mean"]),
                "I_C_diff": abs(ic - p_ctrl["I_C_F1_vs_C1"]["mean"]),
            }
    max_ctrl_diff = max(max(v.values()) for v in ctrl_cmp.values())
    rec("A3_ds003768_B270_all5_controls_match_r13b", max_ctrl_diff <= 1e-13, {"max_diff": max_ctrl_diff, "per_control": ctrl_cmp})

    # Public safety scan
    pat = re.compile("|".join(["s" + "ub-[0-9A-Za-z]+", "/" + "panfs/", "/" + "home/", "/" + "data/" + "neurogroup"]))
    leaks = [str(p.relative_to(HERE)) for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts and pat.search(p.read_text(encoding="utf-8", errors="ignore"))]
    rec("public_safety_zero_leaks", len(leaks) == 0, leaks)

    n_pass = sum(1 for x in checks if x["pass"])
    out = {
        "schema": "icme-r14a-corrections-and-verification-v1",
        "created_utc": c.utc(),
        "wall_s": round(time.time() - t0, 2),
        "total_checks": len(checks),
        "passed": n_pass,
        "failed": len(checks) - n_pass,
        "all_pass": n_pass == len(checks),
        "task_A1_corrected_rankings": a1_out,
        "task_A2_strict_reversal_thresholds": a2_out,
        "task_A3_leave_one_seed_out_J": a3_loso_J,
        "task_A3_six_secondaries_replay": {"max_mean_diff": max_sec_mean_diff, "max_p_diff": max_sec_p_diff, "max_holm_diff": max_sec_h_diff},
        "task_A3_controls_numeric_replay": ctrl_cmp,
        "checks": checks,
    }
    c.write_json(OUT_DIR / "r14a_corrections_and_verification.json", out)
    print(f"R14A_VERIFY: {n_pass}/{len(checks)} PASS (failed={len(checks)-n_pass}, wall_s={out['wall_s']})")
    if n_pass != len(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
