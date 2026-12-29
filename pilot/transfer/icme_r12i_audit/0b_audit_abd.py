#!/usr/bin/env python3
"""ICME-R12I 0B Pre-Implementation Fidelity Audit: Sections A, B, C (float32 check), and D.

Read-only with respect to historical R12H outputs and frozen artifacts.
Writes additive audit outputs under pilot/transfer/icme_r12i_audit/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import pathlib
import sys
import time
from typing import Any

import numpy as np

AUDIT_DIR = pathlib.Path(__file__).resolve().parent
WT = AUDIT_DIR.parents[2]
R12H_DIR = WT / "pilot/transfer/icme_r12h"
R12H_PRIV = pathlib.Path(os.environ.get("ICME_R12H_PRIVATE_ROOT", str(WT.parent / "runs/icme-r12h-internal")))
REPAIR_ROOT = R12H_PRIV / "repaired_v2"
TASK_DIR = REPAIR_ROOT / "tasks"
PD_DIR = REPAIR_ROOT / "per_draw"
AGG_DIR = REPAIR_ROOT / "aggregates"

for d in (R12H_DIR, WT / "pilot/transfer/icme_r10"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import r12h_common as rc  # noqa: E402
import r12h_generator as gen  # noqa: E402

Z95 = 1.959963984540054
LABELS = ("N3", "N6", "N9")
BOOT_REPS = 2000
BOOT_SEED = 20261225


def seed63(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big") & ((1 << 63) - 1)


def read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_json(path: pathlib.Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")


def audit_a_and_b() -> dict[str, Any]:
    """Audit Section A (allocation decision semantics) and Section B (test/ref provenance)."""
    # 1. Load published CSVs
    pub_exp = read_csv(R12H_DIR / "R12H_EXPECTED_RISK_LABELS.csv")
    pub_rev = read_csv(R12H_DIR / "R12H_REVERSALS_PREFS.csv")
    pub_use = read_csv(R12H_DIR / "R12H_USEFULNESS.csv")
    pub_gains = read_csv(R12H_DIR / "R12H_ALLOCATION_GAINS.csv")

    # Assert uniqueness on explicit composite keys
    def check_unique(rows, key_fn, label):
        seen = set()
        dups = 0
        for r in rows:
            k = key_fn(r)
            if k in seen:
                dups += 1
            seen.add(k)
        return {"table": label, "n_rows": len(rows), "n_unique": len(seen), "n_dups": dups, "ok": dups == 0}

    key_checks = [
        check_unique(pub_exp, lambda r: (r["grid"], r["rep"], r["condition"], r["arm"]), "expected_risk_labels"),
        check_unique(pub_rev, lambda r: (r["grid"], r["rep"], r["condition"], r["arm_a"], r["arm_b"]), "reversals_prefs"),
        check_unique(pub_use, lambda r: (r["grid"], r["rep"], r["condition"], r["arm"]), "usefulness"),
        check_unique(pub_gains, lambda r: (r["grid"], r["rep"], r["condition"], r["arm"]), "allocation_gains"),
    ]

    # Verify preferred_label_margin_N3_N9 == nmse_N3 - nmse_N9 exactly
    margin_max_diff = 0.0
    n6_cases = []
    for r in pub_exp:
        m3 = float(r["nmse_N3_mean"])
        m6 = float(r["nmse_N6_mean"])
        m9 = float(r["nmse_N9_mean"])
        old_margin = float(r["preferred_label_margin_N3_N9"])
        diff = abs(old_margin - (m3 - m9))
        margin_max_diff = max(margin_max_diff, diff)
        if r["grid"] == "reference" and r["preferred_label"] == "N6":
            n6_cases.append({
                "rep": r["rep"],
                "condition": r["condition"],
                "arm": r["arm"],
                "nmse_N3": m3,
                "nmse_N6": m6,
                "nmse_N9": m9,
                "endpoint_G_N3_N9": m3 - m9,
                "best_minus_second_best": sorted([m3, m6, m9])[1] - sorted([m3, m6, m9])[0],
            })

    # Reconstruct primary test and reference per_draw arrays from repaired_v2/per_draw
    pd_data = {}
    for grid in ("primary", "reference"):
        for rep in ("C1", "F1"):
            with np.load(PD_DIR / f"per_draw_{grid}_{rep}.npz", allow_pickle=True) as z:
                conds = [str(x) for x in z["conditions"].tolist()]
                arms = [str(x) for x in z["arms"].tolist()]
                metrics = [str(x) for x in z["metrics"].tolist()]
                assert conds == list(rc.PRIMARY_COND_NAMES), f"condition order mismatch in {grid}/{rep}"
                assert arms == list(rc.ARMS), f"arm order mismatch in {grid}/{rep}"
                assert metrics == list(rc.METRICS), f"metric order mismatch in {grid}/{rep}"
                pd_data[(grid, rep)] = {
                    "conditions": conds,
                    "arms": arms,
                    "metrics": metrics,
                    "N3": np.asarray(z["label_N3"], dtype=np.float64),
                    "N6": np.asarray(z["label_N6"], dtype=np.float64),
                    "N9": np.asarray(z["label_N9"], dtype=np.float64),
                }

    # Check draw counts and identical condition/arm/metric ordering
    completeness = {
        "primary_C1_shape": list(pd_data[("primary", "C1")]["N3"].shape),
        "primary_F1_shape": list(pd_data[("primary", "F1")]["N3"].shape),
        "reference_C1_shape": list(pd_data[("reference", "C1")]["N3"].shape),
        "reference_F1_shape": list(pd_data[("reference", "F1")]["N3"].shape),
    }

    # Build usefulness map from primary test draws ONLY
    use_map = {}
    for r in pub_use:
        if r["grid"] == "primary":
            use_map[(r["rep"], r["condition"], r["arm"])] = bool(int(r["useful"]))

    # Section A: Compute full allocation decision semantics on primary reference (100 cells) and pairs (120 cells)
    arm_sem_rows = []
    mi_nmse = rc.METRICS.index("nmse")
    for rep in ("C1", "F1"):
        d = pd_data[("reference", rep)]
        D = d["N3"].shape[1]
        for ci, cname in enumerate(d["conditions"]):
            for ai, arm in enumerate(d["arms"]):
                x3 = d["N3"][ci, :, ai, mi_nmse]
                x6 = d["N6"][ci, :, ai, mi_nmse]
                x9 = d["N9"][ci, :, ai, mi_nmse]
                m3, m6, m9 = float(x3.mean()), float(x6.mean()), float(x9.mean())
                means = {"N3": m3, "N6": m6, "N9": m9}
                ordered = sorted(means.items(), key=lambda kv: (kv[1], kv[0]))
                best_lab, best_val = ordered[0]
                sec_lab, sec_val = ordered[1]
                worst_lab, worst_val = ordered[2]

                # Paired allocation contrasts
                def contrast_stats(a, b):
                    diff = a - b
                    mu = float(diff.mean())
                    se = float(diff.std(ddof=1) / math.sqrt(D))
                    return mu, se, mu - Z95 * se, mu + Z95 * se

                g39, g39_se, g39_lo, g39_hi = contrast_stats(x3, x9)
                g36, g36_se, g36_lo, g36_hi = contrast_stats(x3, x6)
                g69, g69_se, g69_lo, g69_hi = contrast_stats(x6, x9)

                # Reference-draw bootstrap preference stability
                rng = np.random.default_rng(seed63(f"r12i-0ba-prefboot|{BOOT_SEED}|reference|{rep}|{cname}|{arm}"))
                idx = rng.integers(0, D, size=(BOOT_REPS, D))
                bm3 = x3[idx].mean(axis=1)
                bm6 = x6[idx].mean(axis=1)
                bm9 = x9[idx].mean(axis=1)
                bstack = np.stack([bm3, bm6, bm9], axis=1)  # (BOOT_REPS, 3)
                bpref = np.argmin(bstack, axis=1)
                p_n3 = float(np.mean(bpref == 0))
                p_n6 = float(np.mean(bpref == 1))
                p_n9 = float(np.mean(bpref == 2))
                best_idx = {"N3": 0, "N6": 1, "N9": 2}[best_lab]
                stability = float(np.mean(bpref == best_idx))

                arm_sem_rows.append({
                    "grid": "reference",
                    "rep": rep,
                    "condition": cname,
                    "arm": arm,
                    "n_draws": D,
                    "useful_primary_test": int(use_map[(rep, cname, arm)]),
                    "nmse_N3_mean": m3,
                    "nmse_N6_mean": m6,
                    "nmse_N9_mean": m9,
                    "endpoint_G_N3_N9": g39,
                    "endpoint_G_N3_N9_se": g39_se,
                    "endpoint_G_N3_N9_ci95_low": g39_lo,
                    "endpoint_G_N3_N9_ci95_high": g39_hi,
                    "contrast_N3_N6": g36,
                    "contrast_N3_N6_se": g36_se,
                    "contrast_N3_N6_ci95_low": g36_lo,
                    "contrast_N3_N6_ci95_high": g36_hi,
                    "contrast_N6_N9": g69,
                    "contrast_N6_N9_se": g69_se,
                    "contrast_N6_N9_ci95_low": g69_lo,
                    "contrast_N6_N9_ci95_high": g69_hi,
                    "preferred_label": best_lab,
                    "second_best_label": sec_lab,
                    "worst_label": worst_lab,
                    "best_vs_second_margin": float(sec_val - best_val),
                    "best_vs_worst_margin": float(worst_val - best_val),
                    "boot_prob_N3": p_n3,
                    "boot_prob_N6": p_n6,
                    "boot_prob_N9": p_n9,
                    "boot_pref_stability": stability,
                })

    write_csv(AUDIT_DIR / "R12I_0BA_ALLOCATION_SEMANTICS.csv", arm_sem_rows)

    # Check Section B: reconcile published test vs reference 46/120 expected_reversal flags
    rev_by_key = {}
    for r in pub_rev:
        key = (r["grid"], r["rep"], r["condition"], r["arm_a"], r["arm_b"])
        rev_by_key[key] = r

    n_test_flag = 0
    n_ref_flag = 0
    discrepancies = []
    pair_sem_rows = []
    for rep in ("C1", "F1"):
        for cname in rc.PRIMARY_COND_NAMES:
            for a, b in rc.READOUT_PAIRS:
                rt = rev_by_key[("primary", rep, cname, a, b)]
                rr = rev_by_key[("reference", rep, cname, a, b)]
                ft = int(rt["expected_reversal"])
                fr = int(rr["expected_reversal"])
                n_test_flag += ft
                n_ref_flag += fr
                if ft != fr:
                    discrepancies.append({
                        "rep": rep,
                        "condition": cname,
                        "arm_a": a,
                        "arm_b": b,
                        "useful_a_test": int(use_map[(rep, cname, a)]),
                        "useful_b_test": int(use_map[(rep, cname, b)]),
                        "useful_pair_test": int(use_map[(rep, cname, a)] and use_map[(rep, cname, b)]),
                        "test_expected_rev_flag": ft,
                        "ref_expected_rev_flag": fr,
                        "direction": "test_only" if (ft == 1 and fr == 0) else "ref_only",
                        "test_G_a": float(rt["G_a_mean"]),
                        "test_G_b": float(rt["G_b_mean"]),
                        "test_G_diff_ci_low": float(rt["G_diff_ci95_boot_low"]),
                        "test_G_diff_ci_high": float(rt["G_diff_ci95_boot_high"]),
                        "ref_G_a": float(rr["G_a_mean"]),
                        "ref_G_b": float(rr["G_b_mean"]),
                        "ref_G_diff_ci_low": float(rr["G_diff_ci95_boot_low"]),
                        "ref_G_diff_ci_high": float(rr["G_diff_ci95_boot_high"]),
                        "test_pref_a": rt["preferred_label_a"],
                        "test_pref_b": rt["preferred_label_b"],
                        "ref_pref_a": rr["preferred_label_a"],
                        "ref_pref_b": rr["preferred_label_b"],
                    })

                # Also collect pair-level distinction: endpoint sign reversal vs 3-label disagreement
                d_ref = pd_data[("reference", rep)]
                ci = d_ref["conditions"].index(cname)
                ia = d_ref["arms"].index(a)
                ib = d_ref["arms"].index(b)
                ga = d_ref["N3"][ci, :, ia, mi_nmse] - d_ref["N9"][ci, :, ia, mi_nmse]
                gb = d_ref["N3"][ci, :, ib, mi_nmse] - d_ref["N9"][ci, :, ib, mi_nmse]
                end_sign_rev = int(np.sign(ga.mean()) != np.sign(gb.mean()))
                pref_a = rr["preferred_label_a"]
                pref_b = rr["preferred_label_b"]
                label_disagree = int(pref_a != pref_b)
                mu_a = {l: float(d_ref[l][ci, :, ia, mi_nmse].mean()) for l in LABELS}
                mu_b = {l: float(d_ref[l][ci, :, ib, mi_nmse].mean()) for l in LABELS}
                min_a, max_a = min(mu_a.values()), max(mu_a.values())
                min_b, max_b = min(mu_b.values()), max(mu_b.values())
                reg_ab = mu_b[pref_a] - min_b
                reg_ba = mu_a[pref_b] - min_a
                pair_sem_rows.append({
                    "rep": rep,
                    "condition": cname,
                    "arm_a": a,
                    "arm_b": b,
                    "useful_pair_test": int(use_map[(rep, cname, a)] and use_map[(rep, cname, b)]),
                    "ref_expected_reversal_frozen": fr,
                    "ref_endpoint_sign_reversal": end_sign_rev,
                    "ref_preferred_label_a": pref_a,
                    "ref_preferred_label_b": pref_b,
                    "ref_three_label_disagreement": label_disagree,
                    "endpoint_vs_label_class": (
                        "both" if (end_sign_rev and label_disagree)
                        else "endpoint_only" if (end_sign_rev and not label_disagree)
                        else "label_only" if (not end_sign_rev and label_disagree)
                        else "neither"
                    ),
                    "regret_a_to_b": reg_ab,
                    "regret_b_to_a": reg_ba,
                    "rel_regret_a_to_b_vs_range": reg_ab / (max_b - min_b) if (max_b - min_b) > 0 else 0.0,
                    "rel_regret_b_to_a_vs_range": reg_ba / (max_a - min_a) if (max_a - min_a) > 0 else 0.0,
                    "rel_regret_a_to_b_vs_min": reg_ab / min_b if min_b > 0 else 0.0,
                    "rel_regret_b_to_a_vs_min": reg_ba / min_a if min_a > 0 else 0.0,
                    "test_finite_reversal_rate": float(rt["sign_reversal_rate"]),
                    "test_finite_pref_disagreement_rate": float(rt["preference_disagreement_rate"]),
                    "test_expected_rev_flag_NOT_FOR_CLASSIFICATION": ft,
                })

    write_csv(AUDIT_DIR / "R12I_0BA_PAIR_SEMANTICS.csv", pair_sem_rows)
    write_csv(AUDIT_DIR / "R12I_0BB_TEST_REF_DISCREPANCIES.csv", discrepancies)

    # Summarize endpoint vs 3-label classification counts
    class_counts: dict[str, int] = {}
    for r in pair_sem_rows:
        k = r["endpoint_vs_label_class"]
        class_counts[k] = class_counts.get(k, 0) + 1

    # Explicitly extract F1_planted strong A and CV_1SE
    f1s_check = [
        r for r in arm_sem_rows
        if r["rep"] == "F1" and r["condition"] == "F1_planted|shared|correlated|strong"
        and r["arm"] in ("A", "CV_1SE", "C_rho0.01", "fixed_norm100")
    ]

    return {
        "key_uniqueness_checks": key_checks,
        "completeness_shapes": completeness,
        "preferred_label_margin_N3_N9_equals_G_max_diff": margin_max_diff,
        "n_reference_n6_winning_cells": len(n6_cases),
        "n6_winning_cells_reference": n6_cases,
        "f1_planted_strong_reference_arms": f1s_check,
        "endpoint_vs_three_label_counts_ref_120": class_counts,
        "n_primary_test_expected_rev_flags": n_test_flag,
        "n_reference_expected_rev_flags": n_ref_flag,
        "n_test_vs_ref_discrepancies": len(discrepancies),
        "discrepancies": discrepancies,
    }


def audit_c_float32_truncation() -> dict[str, Any]:
    """Quantify float32 per_draw vs float64 sums error across repaired_v2/tasks."""
    max_mean_diff = 0.0
    max_mean_loc = None
    max_closure_f64_pd = 0.0
    checked_tasks = 0
    for rep in ("C1", "C2", "F1", "F2"):
        for ai in range(360):
            p = TASK_DIR / f"task_{rep}_{ai:03d}.npz"
            with np.load(p, allow_pickle=True) as z:
                for gname, cfg in rc.GRIDS.items():
                    if rep not in cfg["reps"]:
                        continue
                    pd_arr = np.asarray(z[f"{gname}__per_draw"], dtype=np.float64)
                    sums_f64 = np.asarray(z[f"{gname}__sums"], dtype=np.float64)
                    counts = np.asarray(z[f"{gname}__counts"], dtype=np.int64)
                    mean_f32 = pd_arr.mean(axis=1)
                    mean_f64 = sums_f64 / counts[:, None, None]
                    diff = np.max(np.abs(mean_f32 - mean_f64))
                    if diff > max_mean_diff:
                        max_mean_diff = float(diff)
                        max_mean_loc = {"rep": rep, "alloc": ai, "grid": gname}
                    # closure of float32 per_draw nmse = zero + energy + align
                    mi_n = rc.METRIC_IDX["nmse"]
                    mi_z = rc.METRIC_IDX["zero_nmse"]
                    mi_e = rc.METRIC_IDX["energy_nmse"]
                    mi_a = rc.METRIC_IDX["alignment_nmse"]
                    cl = float(np.max(np.abs(pd_arr[:, :, :, mi_n] - (pd_arr[:, :, :, mi_z] + pd_arr[:, :, :, mi_e] + pd_arr[:, :, :, mi_a]))))
                    if cl > max_closure_f64_pd:
                        max_closure_f64_pd = cl
            checked_tasks += 1
    return {
        "tasks_checked": checked_tasks,
        "max_mean_abs_diff_f32_per_draw_vs_f64_sums": max_mean_diff,
        "max_mean_diff_location": max_mean_loc,
        "max_decomposition_closure_in_f32_per_draw": max_closure_f64_pd,
    }


def audit_d_generator_and_estimand() -> dict[str, Any]:
    """Verify generator normalization, realized ranks, disjointness, and frozen specs."""
    bundle = gen.load_bundle()
    signals = gen.build_teacher_signals(bundle["features"])
    rank_info = {}
    rms_info = {}
    demean_info = {}
    for k, S in sorted(signals.items()):
        # global RMS
        rms_info[k] = float(np.sqrt(np.mean(S ** 2)))
        # temporal mean per participant x ROI
        demean_info[k] = float(np.max(np.abs(S.mean(axis=1))))
        # realized rank across all 23*120 rows (pooled matrix) and mean per-participant rank
        M_all = S.reshape(-1, rc.Q_ROIS)
        sv_all = np.linalg.svd(M_all, compute_uv=False)
        tol_all = max(M_all.shape) * np.finfo(np.float64).eps * sv_all[0]
        r_all = int(np.sum(sv_all > tol_all))
        r_all_1e10 = int(np.sum(sv_all > 1e-10 * sv_all[0]))
        part_ranks = []
        for pi in range(rc.N_PARTICIPANTS):
            Mp = S[pi]
            svp = np.linalg.svd(Mp, compute_uv=False)
            part_ranks.append(int(np.sum(svp > 1e-10 * svp[0])))
        rank_info[k] = {
            "pooled_rank_eps": r_all,
            "pooled_rank_1e10": r_all_1e10,
            "per_participant_rank_min": int(min(part_ranks)),
            "per_participant_rank_max": int(max(part_ranks)),
            "per_participant_rank_mean": float(np.mean(part_ranks)),
        }

    # Check allocation / eval disjointness and universe core counts
    eval_set = set(int(x) for x in bundle["eval_indices"])
    disjoint_ok = True
    label_counts = {"N3": 0, "N6": 0, "N9": 0}
    for alloc in bundle["allocations"]:
        tr_set = set(int(x) for x in alloc["slot_pid_idx"])
        u_core_set = set(int(x) for x in bundle["universe_core"][alloc["universe"]])
        if (tr_set & eval_set) or (u_core_set & eval_set) or not tr_set.issubset(u_core_set):
            disjoint_ok = False
        label_counts[alloc["label"]] += 1

    # Verify residual draw global RMS normalization on draw 0 for both namespaces
    resid_rms = {}
    for rt in ("correlated", "iid"):
        for ns in ("test", "reference"):
            E = gen.generate_residual_draws(rt, 1, ns)[0]
            resid_rms[f"{rt}|{ns}|draw0"] = float(np.sqrt(np.mean(E ** 2)))

    # Verify draw 0 test != draw 0 reference
    e_t = gen.generate_residual_draws("correlated", 1, "test")[0]
    e_r = gen.generate_residual_draws("correlated", 1, "reference")[0]
    test_ref_corr = float(np.corrcoef(e_t.ravel(), e_r.ravel())[0, 1])

    return {
        "teacher_global_rms": rms_info,
        "teacher_max_temporal_mean": demean_info,
        "teacher_realized_ranks": rank_info,
        "residual_draw0_global_rms": resid_rms,
        "test_vs_ref_draw0_corr": test_ref_corr,
        "shared_normalization_disclosure": {
            "feature_latent_standardization": "all 23 participants x 120 frames, ddof=0 (matches R12H_PROTOCOL.md Section 1.1)",
            "teacher_global_rms": "all 23 participants x 120 frames x 64 ROIs (matches R12H_PROTOCOL.md Section 1.1)",
            "residual_global_rms": "all 23 participants x 120 frames x 64 ROIs (matches R12H_PROTOCOL.md Section 1.2)",
            "interpretation": "Shared normalization across participants; conditional simulation given frozen feature geometry and manifests. No generator modification.",
        },
        "participant_disjoint_ok": disjoint_ok,
        "allocation_label_counts": label_counts,
        "n_eval": len(eval_set),
        "n_universes": len(bundle["universe_core"]),
        "frozen_config_preserved": {
            "alpha_grid": list(rc.ALPHA_GRID),
            "alpha_grid_hist": list(rc.ALPHA_GRID_HIST),
            "fixed_df_rho": rc.FIXED_DF_RHO,
            "fixed_norm_alpha": rc.FIXED_NORM_ALPHA,
            "readout_pairs": [list(p) for p in rc.READOUT_PAIRS],
            "usefulness_ci_z": rc.USEFULNESS_CI_Z,
            "finite_reversal_rate_min": rc.FINITE_REVERSAL_RATE_MIN,
            "useful_min_cells": rc.USEFUL_MIN_CELLS,
        },
    }


def main() -> int:
    t0 = time.time()
    ab = audit_a_and_b()
    print(f"[0B.A/B] done: key_dups={sum(x['n_dups'] for x in ab['key_uniqueness_checks'])}, "
          f"margin_eq_G_diff={ab['preferred_label_margin_N3_N9_equals_G_max_diff']:.2e}, "
          f"n6_winners={ab['n_reference_n6_winning_cells']}, "
          f"discrepancies={ab['n_test_vs_ref_discrepancies']}", flush=True)
    d = audit_d_generator_and_estimand()
    print(f"[0B.D] done: disjoint={d['participant_disjoint_ok']}, "
          f"ranks={ {k: v['pooled_rank_1e10'] for k, v in d['teacher_realized_ranks'].items()} }", flush=True)
    c = audit_c_float32_truncation()
    print(f"[0B.C f32] done: tasks={c['tasks_checked']}, "
          f"max_mean_diff={c['max_mean_abs_diff_f32_per_draw_vs_f64_sums']:.2e}, "
          f"max_f32_closure={c['max_decomposition_closure_in_f32_per_draw']:.2e}", flush=True)

    out = {
        "schema": "icme-r12i-0b-audit-abd-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "section_A_and_B": ab,
        "section_C_float32_check": c,
        "section_D": d,
    }
    write_json(AUDIT_DIR / "R12I_0B_AUDIT_ABD.json", out)
    print(f"[0B] wrote {AUDIT_DIR / 'R12I_0B_AUDIT_ABD.json'} in {out['wall_s']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
