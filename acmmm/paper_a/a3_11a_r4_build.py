"""A3-11A-R4 joint nuisance-constrained GRID construction.

Reuses R3 block construction, support generation, scheduling, convexity, exposure, and
nuisance auditing helpers (leaving R3 files untouched).

Jointly optimizes nested binary selections (x20 <= x200) using scipy.optimize.milp (HiGHS)
with exact integer match-count constraints on unordered pairs (accounting for reversed
ordered pairs: 2 unordered pairs = 4 directed rows per block per state):
  - k20:  40 unordered pairs (80 directed rows) per state
      prep [9, 11], let [1, 2], dig [3, 5], adv [9, 11]
  - k200: 400 unordered pairs (800 directed rows) per state
      prep [88, 112], let [4, 28], dig [28, 52], adv [88, 112]
"""
from __future__ import annotations

import collections
import csv
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, lil_matrix

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
if P not in sys.path:
    sys.path.insert(0, P)

import a3_11a_r3_build as r3  # reuse verified R3 helpers without modifying R3

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_11AR4 = os.path.join(DATA, "paper_a-a3_11a_r4")
SPEC_PATH = os.path.join(P, "A3_11A_R4_FROZEN_SPEC.json")

ATTRS = ["prep", "let", "dig", "adv"]
STATES = r3.STATE_ORDER
CHANCE = r3.ATTR_CHANCE
THRESHOLD = 0.03
POOL_SEEDS = [42, 1027, 3407]
SOLVER_TIME_LIMIT_S = 180

# Exact integer bounds on unordered matching pairs (4 pairs/block/state -> 80 in k20, 800 in k200)
K20_BOUNDS = {"prep": (18, 22), "let": (1, 5), "dig": (6, 10), "adv": (18, 22)}
K200_BOUNDS = {"prep": (176, 224), "let": (8, 56), "dig": (56, 104), "adv": (176, 224)}


def block_match_counts(blk: dict, raw: dict) -> np.ndarray:
    """Return integer array shape (4_states, 4_attrs) with unordered matching pair counts in {0..4}.

    Each block has 8 directed rows (4 unordered pairs) per state.
    Asserts exact directed parity: directed_matches == 2 * unordered_matches for every (state, attr).
    """
    q0, q1 = r3.make_supports(blk, raw)
    rows = q0 + q1
    counts = np.zeros((4, 4), dtype=np.int64)
    for si, st in enumerate(STATES):
        sub = [x for x in rows if x["state"] == st]
        assert len(sub) == 8, f"Expected 8 directed rows per block/state, got {len(sub)}"
        for ai, attr in enumerate(ATTRS):
            dir_m = sum(int(x["audio"][attr] == x["video"][attr]) for x in sub)
            assert dir_m % 2 == 0, f"Expected even directed matches, got {dir_m}"
            counts[si, ai] = dir_m // 2
    return counts


def solve_joint_milp(
    pool: list[dict],
    mcounts: np.ndarray,
    fit_spks: list[str],
    seed: int,
    time_limit_s: int = SOLVER_TIME_LIMIT_S,
    minimax_fallback: bool = False,
) -> tuple[dict, list[int] | None, list[int] | None]:
    """Solve joint nested (x20 <= x200) MILP over recording-disjoint candidate pool.

    mcounts shape: (n_cand, 4_states, 4_attrs) unordered pair match counts.
    """
    n = len(pool)
    n_vars = 2 * n + (1 if minimax_fallback else 0)
    spks = list(fit_spks)
    si_map = {s: i for i, s in enumerate(spks)}
    ci_map = {c: i for i, c in enumerate(r3.COMMANDS)}
    ki_map = {k: i for i, k in enumerate(r3.COLORS)}

    # Build sparse constraint rows dynamically
    rows_A = []
    lb_list = []
    ub_list = []

    def add_row(entries: list[tuple[int, float]], lo: float, hi: float):
        rows_A.append(entries)
        lb_list.append(lo)
        ub_list.append(hi)

    # 1. Nesting: x20[j] - x200[j] <= 0
    for j in range(n):
        add_row([(j, 1.0), (n + j, -1.0)], -np.inf, 0.0)

    # 2. Speaker balance: k20=1/spk, k200=10/spk
    by_spk = collections.defaultdict(list)
    for j, b in enumerate(pool):
        by_spk[b["spk"]].append(j)
    for s in spks:
        idxs = by_spk[s]
        add_row([(j, 1.0) for j in idxs], 1.0, 1.0)
        add_row([(n + j, 1.0) for j in idxs], 10.0, 10.0)

    # 3. Command & color incidence balance: k20=10/each, k200=100/each
    for c in r3.COMMANDS:
        idxs = [j for j, b in enumerate(pool) if c in b["cmd_pair"]]
        add_row([(j, 1.0) for j in idxs], 10.0, 10.0)
        add_row([(n + j, 1.0) for j in idxs], 100.0, 100.0)
    for k in r3.COLORS:
        idxs = [j for j, b in enumerate(pool) if k in b["col_pair"]]
        add_row([(j, 1.0) for j in idxs], 10.0, 10.0)
        add_row([(n + j, 1.0) for j in idxs], 100.0, 100.0)

    # 4. Nuisance match-count constraints across 4 states x 4 attrs x 2 budgets
    t_idx = 2 * n
    for si in range(4):
        for ai, attr in enumerate(ATTRS):
            col = mcounts[:, si, ai]
            nz = np.nonzero(col)[0]
            if not minimax_fallback:
                lo20, hi20 = K20_BOUNDS[attr]
                lo200, hi200 = K200_BOUNDS[attr]
                add_row([(int(j), float(col[j])) for j in nz], float(lo20), float(hi20))
                add_row([(n + int(j), float(col[j])) for j in nz], float(lo200), float(hi200))
            else:
                ch = CHANCE[attr]
                # sum m*x20 / 80 - ch <= t  and  -(sum m*x20 / 80 - ch) <= t
                add_row([(int(j), float(col[j]) / 80.0) for j in nz] + [(t_idx, -1.0)], -np.inf, ch)
                add_row([(int(j), -float(col[j]) / 80.0) for j in nz] + [(t_idx, -1.0)], -np.inf, -ch)
                add_row([(n + int(j), float(col[j]) / 800.0) for j in nz] + [(t_idx, -1.0)], -np.inf, ch)
                add_row([(n + int(j), -float(col[j]) / 800.0) for j in nz] + [(t_idx, -1.0)], -np.inf, -ch)

    A = lil_matrix((len(rows_A), n_vars), dtype=np.float64)
    for ri, ents in enumerate(rows_A):
        for ci, val in ents:
            A[ri, ci] = val
    A_csc = csc_matrix(A)

    rng = np.random.default_rng(seed)
    c_obj = np.zeros(n_vars, dtype=np.float64)
    if minimax_fallback:
        c_obj[t_idx] = 1.0
        # tiny deterministic tie-break on binary vars
        c_obj[:2 * n] = 1e-7 * rng.random(2 * n)
        integrality = np.ones(n_vars, dtype=np.int64)
        integrality[t_idx] = 0
        var_lb = np.zeros(n_vars, dtype=np.float64)
        var_ub = np.ones(n_vars, dtype=np.float64)
        var_ub[t_idx] = 1.0
    else:
        c_obj = 1e-3 * rng.random(n_vars)
        integrality = np.ones(n_vars, dtype=np.int64)
        var_lb = np.zeros(n_vars, dtype=np.float64)
        var_ub = np.ones(n_vars, dtype=np.float64)

    t0 = time.time()
    # scipy.optimize.milp uses HiGHS; official docs:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(var_lb, var_ub),
        constraints=LinearConstraint(A_csc, np.asarray(lb_list), np.asarray(ub_list)),
        options={"time_limit": float(time_limit_s), "disp": False},
    )
    elapsed = time.time() - t0

    meta = {
        "mode": "minimax_fallback" if minimax_fallback else "hard_03_exact_integer",
        "solver_status": int(res.status),
        "solver_success": bool(res.success),
        "solver_message": str(res.message),
        "fun": None if res.fun is None else float(res.fun),
        "mip_gap": None if getattr(res, "mip_gap", None) is None else float(res.mip_gap),
        "mip_dual_bound": None if getattr(res, "mip_dual_bound", None) is None else float(res.mip_dual_bound),
        "mip_node_count": None if getattr(res, "mip_node_count", None) is None else int(res.mip_node_count),
        "solve_seconds": float(elapsed),
        "n_candidates": n,
        "n_vars": n_vars,
        "n_constraints": len(rows_A),
        "seed": int(seed),
    }

    if res.x is None:
        return meta, None, None
    x20 = [j for j in range(n) if res.x[j] > 0.5]
    x200 = [j for j in range(n) if res.x[n + j] > 0.5]
    return meta, x20, x200


def verify_integer_counts(mcounts_sub: np.ndarray, denom: int, label: str) -> dict:
    """Summarize exact integer match counts, directed counts, and deviation from chance."""
    sums = mcounts_sub.sum(axis=0)  # (4_states, 4_attrs)
    max_dev = 0.0
    per_attr = {}
    for ai, attr in enumerate(ATTRS):
        ch = CHANCE[attr]
        by_st = {}
        for si, st in enumerate(STATES):
            u_m = int(sums[si, ai])
            rate = u_m / float(denom)
            dev = abs(rate - ch)
            max_dev = max(max_dev, dev)
            by_st[st] = {
                "unordered_matches": u_m,
                "unordered_denom": denom,
                "directed_matches": 2 * u_m,
                "directed_denom": 2 * denom,
                "match_rate": float(rate),
                "abs_dev": float(dev),
            }
        per_attr[attr] = {
            "chance": ch,
            "max_abs_dev": max(v["abs_dev"] for v in by_st.values()),
            "min_unordered_matches": min(v["unordered_matches"] for v in by_st.values()),
            "max_unordered_matches": max(v["unordered_matches"] for v in by_st.values()),
            "by_state": by_st,
        }
    return {
        "budget": label,
        "denom_unordered": denom,
        "denom_directed": 2 * denom,
        "max_abs_dev": float(max_dev),
        "passes_03": bool(max_dev <= THRESHOLD + 1e-12),
        "per_attr": per_attr,
    }


def main() -> None:
    t0 = time.time()
    c0 = time.process_time()
    os.makedirs(PRIV_11AR4, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    raw = r3.parse_raw()
    hist = json.load(open(r3.HIST_MAN))
    fit_spks = hist["fit_speakers"]
    assert len(raw) == 34000 and len(fit_spks) == 20
    end_samples = {v["end_sample"] for v in raw.values()}
    assert end_samples == {74500}

    assignments_priv = {}
    assignments_summary = {}
    solver_evidence = {}
    block_sigs_200 = {}
    rec_sets_200 = {}

    for ag, pseed in enumerate(POOL_SEEDS):
        akey = f"assign{ag}"
        rng_pack = np.random.default_rng(100000 + pseed)
        pool = []
        for s in fit_spks:
            recs_s = [v for (sp, _), v in raw.items() if sp == s]
            blks_s = r3.pack_random_natural_blocks(recs_s, rng_pack)
            pool.extend(blks_s)

        mcounts = np.stack([block_match_counts(b, raw) for b in pool], axis=0)
        # Attempt 1: exact hard 0.03 integer-constrained joint MILP
        meta, i20, i200 = solve_joint_milp(pool, mcounts, fit_spks, seed=200000 + pseed, minimax_fallback=False)
        fallback_used = False
        if i20 is None or i200 is None:
            # Fallback: minimax worst deviation across both budgets, 4 attrs, 4 states
            meta_fb, i20, i200 = solve_joint_milp(pool, mcounts, fit_spks, seed=300000 + pseed, minimax_fallback=True)
            solver_evidence[akey] = {"hard_03_attempt": meta, "minimax_fallback": meta_fb}
            fallback_used = True
        else:
            solver_evidence[akey] = {"hard_03_attempt": meta, "minimax_fallback": None}

        assert i20 is not None and i200 is not None, f"Both hard and fallback MILP failed for {akey}"
        assert set(i20).issubset(set(i200))

        b20 = [pool[j] for j in i20]
        b200 = [pool[j] for j in i200]
        ic20 = verify_integer_counts(mcounts[i20], 80, "k20")
        ic200 = verify_integer_counts(mcounts[i200], 800, "k200")
        d20, _ = r3.eval_cat_dev_4state(b20, raw)
        d200, _ = r3.eval_cat_dev_4state(b200, raw)
        assert abs(d20 - ic20["max_abs_dev"]) <= 1e-12
        assert abs(d200 - ic200["max_abs_dev"]) <= 1e-12

        sched = r3.build_fixed_bg_schedule(b20, b200, seed=500000 + pseed)
        assignments_priv[akey] = {
            "pool_seed": pseed,
            "fallback_used": fallback_used,
            "k20_blocks": b20,
            "k200_blocks": b200,
            "schedule": sched,
        }
        assignments_summary[akey] = {
            "pool_seed": pseed,
            "n_candidates": len(pool),
            "fallback_used": fallback_used,
            "k20_max_cat_dev": d20,
            "k20_passes_03": ic20["passes_03"],
            "k200_max_cat_dev": d200,
            "k200_passes_03": ic200["passes_03"],
            "joint_passes_03": bool(ic20["passes_03"] and ic200["passes_03"]),
            "k20_integer_counts": ic20,
            "k200_integer_counts": ic200,
        }
        block_sigs_200[akey] = {(b["spk"], tuple(sorted(r["code"] for cr in b["cells"].values() for r in cr))) for b in b200}
        rec_sets_200[akey] = {(b["spk"], r["code"]) for b in b200 for cr in b["cells"].values() for r in cr}
        print(
            f"[{akey}] pool={len(pool)} hard_status={meta['solver_status']} "
            f"({meta['solve_seconds']:.2f}s) fallback={fallback_used} "
            f"k20_dev={d20:.5f} (pass={ic20['passes_03']}) k200_dev={d200:.5f} (pass={ic200['passes_03']})",
            flush=True,
        )

    # Distinctness across the 3 assignments
    distinctness = {}
    for a, b in [("assign0", "assign1"), ("assign0", "assign2"), ("assign1", "assign2")]:
        distinctness[f"{a}_vs_{b}"] = {
            "shared_k200_blocks": len(block_sigs_200[a] & block_sigs_200[b]),
            "shared_k200_recordings": len(rec_sets_200[a] & rec_sets_200[b]),
            "rec_jaccard": float(len(rec_sets_200[a] & rec_sets_200[b]) / len(rec_sets_200[a] | rec_sets_200[b])),
        }

    # Save private manifest
    manifest_path = os.path.join(PRIV_11AR4, "grid_r4_3assign_24sched_v1.json")
    manifest = {
        "schema_version": "paper_a_a3_11a_r4_manifest_v1",
        "date": "2026-12-29",
        "fit_speakers": fit_spks,
        "dev_speakers": hist["dev_speakers"],
        "eval_speakers": hist["eval_speakers"],
        "assignments": assignments_priv,
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f)

    # Certify ALL 3 assignments x 8 schedules = 24 schedules
    sched_certs = {}
    exposure_audit = {}
    nuisance_rows = []
    crop_diag = {}
    max_p_err_all = 0.0
    max_grad_all = 0.0
    all_24_convex_ok = True
    all_24_bool_ok = True

    for ag in range(3):
        akey = f"assign{ag}"
        ap = assignments_priv[akey]
        k20, k200, sched = ap["k20_blocks"], ap["k200_blocks"], ap["schedule"]
        k20_sup = [r3.make_supports(b, raw) for b in k20]
        k200_sup = [r3.make_supports(b, raw) for b in k200]

        rec_k20 = {(b["spk"], r["code"]) for b in k20 for cr in b["cells"].values() for r in cr}
        rec_k200 = {(b["spk"], r["code"]) for b in k200 for cr in b["cells"].values() for r in cr}
        arr_gaps = np.asarray([raw[k]["gap_col_to_prep_s"] for k in sorted(rec_k200)], dtype=np.float64)
        crop_diag[akey] = {
            "n_recordings": len(arr_gaps),
            "median_gap_s": float(np.median(arr_gaps)),
            "frac_overlap_0ms": float(np.mean(arr_gaps < 0.0)),
            "frac_overlap_20ms": float(np.mean(arr_gaps < 0.020)),
            "frac_overlap_50ms": float(np.mean(arr_gaps < 0.050)),
            "frac_overlap_100ms": float(np.mean(arr_gaps < 0.100)),
            "frac_overlap_200ms": float(np.mean(arr_gaps < 0.200)),
        }

        for k_name, upd, sups in [("k20", sched["upd_k20"], k20_sup), ("k200", sched["upd_k200"], k200_sup)]:
            for direction in ("up", "down"):
                bg_plain, dist_plain = [], []
                for t in range(200):
                    for bi in sched["bg_groups"][sched["upd_bg_group"][t]]:
                        bg_plain.extend(k200_sup[bi][0 if direction == "up" else 1])
                    dist_plain.extend(sups[upd[t]][1 if direction == "up" else 0])
                nuisance_rows.extend(r3.audit_nuisances_stream(bg_plain, {"assign": akey, "budget": k_name, "direction": direction, "stream": "bg"}))
                nuisance_rows.extend(r3.audit_nuisances_stream(dist_plain, {"assign": akey, "budget": k_name, "direction": direction, "stream": "dist"}))

                for alpha in (0.01, 0.10):
                    srows, dist_w = [], []
                    p_emp = np.zeros(4, dtype=np.float64)
                    for t in range(200):
                        for bi in sched["bg_groups"][sched["upd_bg_group"][t]]:
                            w = (1.0 - alpha) / (200.0 * 160.0)
                            for r in k200_sup[bi][0 if direction == "up" else 1]:
                                srows.append((r, w))
                                p_emp[STATES.index(r["state"])] += w
                        w = alpha / (200.0 * 16.0)
                        for r in sups[upd[t]][1 if direction == "up" else 0]:
                            srows.append((r, w))
                            dist_w.append((r, w))
                            p_emp[STATES.index(r["state"])] += w
                    p_ref = (
                        np.array([(1 - alpha) / 2, alpha / 2, alpha / 2, (1 - alpha) / 2])
                        if direction == "up"
                        else np.array([alpha / 2, (1 - alpha) / 2, (1 - alpha) / 2, alpha / 2])
                    )
                    perr = float(np.max(np.abs(p_emp - p_ref)))
                    max_p_err_all = max(max_p_err_all, perr)
                    conv = r3.check_additive_convexity_bound(srows)
                    max_grad_all = max(max_grad_all, conv["max_abs_recording_gradient_at_zero"])
                    if not conv["convex_nll_ge_ln2_certified"]:
                        all_24_convex_ok = False
                    risks = r3.rule_risks_for(p_emp)
                    zc = [x["truth"] for x in risks if abs(x["risk_C"]) < 1e-12]
                    zk = [x["truth"] for x in risks if abs(x["risk_K"]) < 1e-12]
                    if zc != ["0011"] or zk != ["0101"]:
                        all_24_bool_ok = False
                    sched_certs[f"{akey}|{k_name}|{direction}|a{alpha:.2f}"] = {
                        "n_presentations": len(srows),
                        "max_p_err": perr,
                        "zero_risk_C": zc,
                        "zero_risk_K": zk,
                        "n_boolean_rules": len(risks),
                        **conv,
                    }
                    if direction == "up":
                        exposure_audit[f"{akey}|{k_name}|a{alpha:.2f}"] = {
                            "n_k20_unique_recordings": len(rec_k20),
                            "n_k200_unique_recordings": len(rec_k200),
                            "k20_subset_k200": rec_k20.issubset(rec_k200),
                            "distinguishing_only": r3.exposure_stats(dist_w),
                            "combined_bg_plus_dist": r3.exposure_stats(srows),
                        }

    nuis_csv = os.path.join(P, "A3_11A_R4_NUISANCE_AUDIT.csv")
    fieldnames = [
        "assign", "budget", "direction", "stream", "kind", "feature", "target",
        "chance", "overall_mean", "is_constant", "max_4state_abs_dev_from_chance",
        "passes_03_threshold", "label_assoc_diff_y1_minus_y0",
        "state_00", "state_01", "state_10", "state_11",
    ]
    with open(nuis_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(nuisance_rows)

    all_joint_pass_03 = all(v["joint_passes_03"] for v in assignments_summary.values())
    status = "A3_11A_R4_BUILD_VERIFIED" if (len(sched_certs) == 24 and all_24_convex_ok and all_24_bool_ok and max_p_err_all <= 1e-12) else "A3_11A_R4_BUILD_FAILED"

    receipt = {
        "schema_version": "paper_a_a3_11a_r4_build_receipt_v1",
        "status": status,
        "date": "2026-12-29",
        "manifest_path": manifest_path,
        "manifest_sha256": r3.sha_file(manifest_path),
        "spec_sha256": r3.sha_file(SPEC_PATH),
        "n_raw_alignments": len(raw),
        "timestamp_end_sample_unique": sorted(end_samples),
        "n_assignments": 3,
        "n_schedules_certified": len(sched_certs),
        "all_3_assignments_joint_pass_03": all_joint_pass_03,
        "all_24_convex_nll_ge_ln2_certified": all_24_convex_ok,
        "all_24_boolean_singleton_certified": all_24_bool_ok,
        "max_p_err_all_24": float(max_p_err_all),
        "max_abs_recording_gradient_at_zero_all_24": float(max_grad_all),
        "solver_evidence": solver_evidence,
        "distinctness": distinctness,
        "assignments_summary": assignments_summary,
        "crop_boundary_diagnostics": crop_diag,
        "exposure_audit": exposure_audit,
        "schedules": sched_certs,
        "nuisance_audit_csv": "acmmm/paper_a/A3_11A_R4_NUISANCE_AUDIT.csv",
        "n_nuisance_rows": len(nuisance_rows),
        "cpu_seconds": time.process_time() - c0,
        "wall_seconds": time.time() - t0,
    }
    rec_path = os.path.join(R, "A3_11A_R4_BUILD_RECEIPT.json")
    with open(rec_path, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"STATUS={status} joint_pass_03={all_joint_pass_03} n_sched={len(sched_certs)} max_p_err={max_p_err_all:.3e} max_grad={max_grad_all:.3e} wall={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
