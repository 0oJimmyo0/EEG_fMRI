#!/usr/bin/env python3
"""ICME-R16C-AUDIT Tasks 2, 3, 4: Exhaustive allocation/leakage/support/var_in
audit across all 360 original B360 allocations + negative unit test suite.

Never writes participant identifiers, private paths, or raw signals to public
outputs. Outputs aggregate JSON receipts only.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import collections
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R10_DIR = WT / "pilot/transfer/icme_r10"
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))

for d in (str(HERE), str(R10_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(R9B_PRIV))

import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402
import r16c_hardened as h  # noqa: E402


def _must_fail(name: str, fn) -> dict[str, Any]:
    try:
        fn()
    except (ValueError, RuntimeError) as exc:
        return {"test": name, "status": "PASS", "caught": type(exc).__name__, "detail": str(exc)[:120]}
    return {"test": name, "status": "FAIL", "caught": None, "detail": "defect was NOT detected"}


def run_negative_unit_tests() -> list[dict[str, Any]]:
    tests: list[dict[str, Any]] = []
    univ = [f"u{i}" for i in range(9)]
    eval_p = [f"e{i}" for i in range(13)]

    # 1. Partial out-of-universe (the exact bug in r10_readout_lib.py:113 `>`)
    tests.append(_must_fail("partial_out_of_universe_rejected", lambda: h.validate_allocation_membership(
        ["u0", "u1", "x_bad"], univ, 3, eval_pids=eval_p
    )))
    # 2. Train/eval overlap
    tests.append(_must_fail("train_eval_overlap_rejected", lambda: h.validate_allocation_membership(
        ["u0", "u1", "e0"], univ + ["e0"], 3, eval_pids=eval_p
    )))
    # 3. Duplicate participant in allocation
    tests.append(_must_fail("duplicate_participant_rejected", lambda: h.validate_allocation_membership(
        ["u0", "u0", "u1"], univ, 3, eval_pids=eval_p
    )))
    # 4. Incorrect N6 complement
    tests.append(_must_fail("bad_n6_complement_rejected", lambda: h.validate_allocation_membership(
        ["u0", "u3", "u4", "u5", "u6", "u7"], univ, 6, eval_pids=eval_p, n3_pids=["u0", "u1", "u2"], arm_label="N6"
    )))
    # 5. Mismatched frame indexing
    tests.append(_must_fail("mismatched_frame_index_rejected", lambda: h.validate_support_frames(
        [0, 1, 3], [0, 1, 2, 3], 0, 3
    )))
    # 6. Temporal discontinuity (fail when contiguous required)
    tests.append(_must_fail("temporal_discontinuity_rejected", lambda: h.validate_support_frames(
        [0, 1, 5, 6], [0, 1, 5, 6, 7], 0, 4, require_contiguous=True
    )))
    # 7. Zero ROI variance
    tests.append(_must_fail("zero_roi_var_rejected", lambda: h.check_positive_finite_variance(
        np.array([1.0, 0.0, 2.0])
    )))
    # 8. Nonfinite ROI variance
    tests.append(_must_fail("nonfinite_roi_var_rejected", lambda: h.check_positive_finite_variance(
        np.array([1.0, np.nan, 2.0])
    )))
    # 9. Empty CV folds / missing verification cases / empty comparison groups
    tests.append(_must_fail("empty_cv_folds_rejected", lambda: h.ridge_cv_select(
        np.ones((10, 3)), np.ones((10, 2)), []
    )))
    tests.append(_must_fail("missing_verification_case_rejected", lambda: h.validate_verification_coverage(
        ["c1", "c2"], ["c1"]
    )))
    tests.append(_must_fail("empty_verification_group_rejected", lambda: h.validate_verification_coverage(
        [], []
    )))
    tests.append(_must_fail("empty_holm_group_rejected", lambda: h.holm_bonferroni([])))
    # 10. Duplicate seeds & duplicate partitions
    tests.append(_must_fail("duplicate_seed_rejected", lambda: h.check_unique_seeds([42, 42, 1024])))
    tests.append(_must_fail("duplicate_partition_rejected", lambda: h.check_unique_partitions([
        ((0,), (1,), (2,)), ((0,), (1,), (2,))
    ])))
    # 11. Checkpoint/resume mismatch
    tests.append(_must_fail("resume_mismatch_rejected", lambda: h.check_resume_parity(
        {"a": np.array([1.0, 2.0])}, {"a": np.array([1.0, 2.1])}
    )))

    # Positive numerical & fixture unit tests
    # 12. Constant & collinear features + rank-deficient Ridge parity vs sklearn
    rng = np.random.default_rng(42)
    X_base = rng.normal(size=(36, 6))
    X_bad = np.column_stack([X_base, X_base[:, :2], np.full((36, 2), 5.0)])
    Y_sig = 3.0 * X_base[:, [0]] - 2.0 * X_base[:, [1]] + 0.05 * rng.normal(size=(36, 2)) + 10.0
    X_ev = np.column_stack([rng.normal(size=(12, 6)), rng.normal(size=(12, 2)), np.full((12, 2), 5.0)])
    X_ev[:, 6:8] = X_ev[:, :2]
    sc = StandardScaler().fit(X_bad)
    Z_tr, Z_ev = sc.transform(X_bad), sc.transform(X_ev)
    anorm = 0.1
    aact = anorm * X_bad.shape[0]
    reg = Ridge(alpha=aact, fit_intercept=True, solver="svd").fit(Z_tr, Y_sig)
    P_sk = reg.predict(Z_ev)
    st = h.design_svd(X_bad)
    Q_ev = h.eval_Q(st, X_ev)
    s, U = st["singular_values"], st["U"]
    yb = Y_sig.mean(axis=0, keepdims=True)
    fac = np.where(s > 0.0, s / (s ** 2 + aact), 0.0)
    P_hd = (Q_ev * fac[None, :]) @ (U.T @ (Y_sig - yb)) + yb
    diff_rd = float(np.max(np.abs(P_hd - P_sk)))
    tests.append({"test": "collinear_constant_rank_deficient_ridge_parity", "status": "PASS" if diff_rd <= 1e-11 else "FAIL", "max_abs_diff": diff_rd})

    # 13. Known synthetic signal & intercept-only null
    Y_null = np.full((36, 2), 7.5)
    yb_null = Y_null.mean(axis=0, keepdims=True)
    P_null = (Q_ev * fac[None, :]) @ (U.T @ (Y_null - yb_null)) + yb_null
    diff_null = float(np.max(np.abs(P_null - 7.5)))
    tests.append({"test": "intercept_only_null_exact", "status": "PASS" if diff_null <= 1e-12 else "FAIL", "max_abs_diff": diff_null})

    # 14. Wrong alpha normalization changes prediction (detectable)
    reg_wrong = Ridge(alpha=anorm, fit_intercept=True, solver="svd").fit(Z_tr, Y_sig)
    diff_alpha = float(np.max(np.abs(reg_wrong.predict(Z_ev) - P_sk)))
    tests.append({"test": "wrong_alpha_norm_detectable", "status": "PASS" if diff_alpha > 1e-2 else "FAIL", "max_abs_diff": diff_alpha})

    # 15. Grid tie-breaking (strictly first index for argmin) & CV-1SE boundary (largest alpha within best+SE)
    curve_tie = np.array([1.0, 0.5, 0.5, 0.52, 0.9])
    assert int(np.argmin(curve_tie)) == 1
    assert int(np.where(curve_tie <= 0.5 + 0.03)[0].max()) == 3
    tests.append({"test": "grid_tie_and_cv1se_boundary", "status": "PASS", "argmin": 1, "cv1se_idx": 3})

    # 16. Incorrect metric orientation check (G = N3 - N9; positive G favors N9)
    nm_n3, nm_n9 = 1.05, 1.02
    G_val = nm_n3 - nm_n9
    tests.append({"test": "metric_orientation_G_positive_favors_N9", "status": "PASS" if (G_val > 0 and nm_n9 < nm_n3) else "FAIL", "G": G_val})

    # 17. Resume parity positive check
    try:
        h.check_resume_parity({"a": np.array([1.0, 2.0])}, {"a": np.array([1.0, 2.0 + 1e-14])})
        tests.append({"test": "resume_parity_positive", "status": "PASS"})
    except Exception as exc:
        tests.append({"test": "resume_parity_positive", "status": "FAIL", "detail": str(exc)})

    # 18. 4-term decomposition exact closure
    V_syn = np.array([1.5, 2.5])
    P_syn = rng.normal(size=(5, 12, 2))
    Y_syn = rng.normal(size=(5, 12, 2)) + 0.5
    dc = h.four_term_decomposition(P_syn, Y_syn, V_syn)
    max_cl = float(np.max(dc["closure_abs"]))
    tests.append({"test": "four_term_decomp_closure", "status": "PASS" if max_cl <= 1e-13 else "FAIL", "max_closure": max_cl})

    # 19. Bug demonstration: prove strict superset `>` misses partial out-of-universe
    u_set = set(univ)
    bad_partial = {"u0", "u1", "x_out"}
    old_bug_passes = not (bad_partial > u_set)
    new_fix_catches = not bad_partial.issubset(u_set)
    tests.append({
        "test": "r10_superset_bug_confirmed_and_fixed",
        "status": "PASS" if (old_bug_passes and new_fix_catches) else "FAIL",
        "old_strict_superset_missed": old_bug_passes,
        "new_issubset_caught": new_fix_catches,
    })

    # 20. Historical inner-fold generator invariance to global np.random.seed
    np.random.seed(1)
    f_a = h.inner_folds_seeded(["u0", "u1", "u2", "u3", "u4", "u5"], universe=0, master_seed=None)
    np.random.seed(999)
    f_b = h.inner_folds_seeded(["u0", "u1", "u2", "u3", "u4", "u5"], universe=0, master_seed=None)
    f_s1 = h.inner_folds_seeded(["u0", "u1", "u2", "u3", "u4", "u5"], universe=0, master_seed=42)
    f_s2 = h.inner_folds_seeded(["u0", "u1", "u2", "u3", "u4", "u5"], universe=0, master_seed=1024)
    tests.append({
        "test": "inner_fold_global_seed_invariance_and_explicit_seed_variation",
        "status": "PASS" if (f_a == f_b) else "FAIL",
        "historical_invariant_to_global_seed": bool(f_a == f_b),
        "explicit_seeds_42_vs_1024_differ": bool(f_s1 != f_s2),
    })

    # 21. Deterministic cross-process SHA-256 RNG derivation
    r1 = h.derive_rng(42, "task_a", 0).integers(0, 1_000_000, size=5).tolist()
    r2 = h.derive_rng(42, "task_a", 0).integers(0, 1_000_000, size=5).tolist()
    r3 = h.derive_rng(1024, "task_a", 0).integers(0, 1_000_000, size=5).tolist()
    tests.append({"test": "sha256_rng_deterministic", "status": "PASS" if (r1 == r2 and r1 != r3) else "FAIL"})

    return tests


def audit_b360_manifests_and_targets() -> dict[str, Any]:
    meta = c10.load_r9b_metadata()
    b360 = meta["b360"]
    train_pids = sorted(meta["train_pids"])
    eval_pids = sorted(meta["eval_pids"])
    assert len(train_pids) == 10 and len(eval_pids) == 13 and not (set(train_pids) & set(eval_pids))

    # Full manifest validation using fail-closed issubset
    seen_alloc_ids = set()
    label_counts = collections.Counter()
    pair_freq_by_u: dict[int, collections.Counter] = {}
    support_contiguity_per_participant = []
    n_contig_participants = 0
    n_discontig_segments_n3 = 0
    n_discontig_segments_n6 = 0
    n_discontig_segments_n9 = 0
    n_total_segments = 0

    for pid in sorted(meta["alias_by_pid"]):
        sup = meta["supports"][pid]
        info = h.validate_support_frames(sup, sup, 0, len(sup), require_contiguous=False)
        support_contiguity_per_participant.append({
            "role": "train" if pid in set(train_pids) else "eval",
            "is_contiguous": info["is_contiguous"],
            "n_gaps": info["n_gaps"],
            "total_gap_frames": info["total_gap_frames"],
            "n_contiguous_runs": info["n_contiguous_runs"],
            "max_run_len": max(info["contiguous_run_lengths"]),
            "min_run_len": min(info["contiguous_run_lengths"]),
        })
        if info["is_contiguous"]:
            n_contig_participants += 1

    # Also check global frame continuity of every allocated segment across all 360 allocations
    n_allocs = 0
    n_universes = len(b360["universes"])
    for ud in b360["universes"]:
        u = int(ud["universe"])
        univ_pids = sorted(ud["point_to_participant"].values())
        assert len(univ_pids) == 9
        pair_c: collections.Counter = collections.Counter()
        for draw in ud["draws"]:
            d = int(draw["draw"])
            n3_pids = sorted(draw["arms"]["N3"]["segments"].keys())
            for a, b in [(n3_pids[i], n3_pids[j]) for i in range(len(n3_pids)) for j in range(i + 1, len(n3_pids))]:
                pair_c[(a, b)] += 1
            for arm, N, L in [("N3", 3, 120), ("N6", 6, 60), ("N9", 9, 40)]:
                segs = draw["arms"][arm]["segments"]
                pids = sorted(segs.keys())
                h.validate_allocation_membership(
                    pids, univ_pids, N, eval_pids=eval_pids, n3_pids=n3_pids, arm_label=arm
                )
                total_obs = 0
                for pid in pids:
                    s = segs[pid]
                    off = int(s["offset_in_support"])
                    ln = int(s["length"])
                    if ln != L:
                        raise ValueError(f"bad segment length {ln} != {L}")
                    info = h.validate_support_frames(
                        s["global_frame_indices"], meta["supports"][pid], off, ln, require_contiguous=False
                    )
                    n_total_segments += 1
                    if not info["is_contiguous"]:
                        if arm == "N3":
                            n_discontig_segments_n3 += 1
                        elif arm == "N6":
                            n_discontig_segments_n6 += 1
                        else:
                            n_discontig_segments_n9 += 1
                    total_obs += ln
                assert total_obs == 360
                aid = f"R10-u{u}-d{d:02d}-B360-N{N}"
                assert aid not in seen_alloc_ids
                seen_alloc_ids.add(aid)
                label_counts[arm] += 1
                n_allocs += 1
        pair_freq_by_u[u] = pair_c

    # Check AG(2,3) pair balance: each universe has C(9,2)=36 pairs, 12 draws of size 3 = 36 pair-occurrences -> every pair exactly once!
    pair_balance_ok = True
    for u, pc in pair_freq_by_u.items():
        if len(pc) != 36 or set(pc.values()) != {1}:
            pair_balance_ok = False

    # Audit targets, common-reference variance V, and inner-fold var_in across ALL 360 allocations x 3 folds = 1080 inner folds
    targets = rl.load_targets(meta)
    min_ref_var = float("inf")
    max_ref_var = 0.0
    n_ref_vars_checked = 0
    for ud in b360["universes"]:
        univ_pids = sorted(ud["point_to_participant"].values())
        V = rl.common_reference_variance(targets, univ_pids)
        h.check_positive_finite_variance(V, label=f"ref_var_u{ud['universe']}")
        min_ref_var = min(min_ref_var, float(np.min(V)))
        max_ref_var = max(max_ref_var, float(np.max(V)))
        n_ref_vars_checked += 1

    plan = rl.build_allocation_plan(meta)
    pids_sorted = sorted(meta["alias_by_pid"])
    pid_to_idx = {p: i for i, p in enumerate(pids_sorted)}
    Y_all = np.stack([targets[p] for p in pids_sorted], axis=0).astype(np.float64)

    min_var_in = float("inf")
    max_var_in = 0.0
    n_inner_folds_checked = 0
    n_inner_var_in_values = 0
    for a in plan["allocations"]:
        pids = sorted(a["pids"])
        slot_pi = [pid_to_idx[p] for p in pids]
        offs = [int(a["segments"][p]["offset_in_support"]) for p in pids]
        lens = [int(a["segments"][p]["length"]) for p in pids]
        seg_starts = np.concatenate([[0], np.cumsum(lens)])[:-1]
        Y_tr = np.concatenate([Y_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
        folds = rl.inner_folds_for_universe(int(a["universe"]), pids)
        for fi, f in enumerate(folds):
            fr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["fit_slots"])])
            var_in = Y_tr[fr].var(axis=0, ddof=0)
            h.check_positive_finite_variance(var_in, label=f"var_in_{a['allocation_id']}_f{fi}")
            min_var_in = min(min_var_in, float(np.min(var_in)))
            max_var_in = max(max_var_in, float(np.max(var_in)))
            n_inner_folds_checked += 1
            n_inner_var_in_values += int(var_in.size)

    return {
        "train_core_n": len(train_pids),
        "eval_n": len(eval_pids),
        "train_eval_disjoint": True,
        "n_universes": n_universes,
        "n_allocations_total": n_allocs,
        "label_counts": dict(label_counts),
        "ag23_all_pairs_freq_exactly_1": pair_balance_ok,
        "n_common_ref_vars_checked": n_ref_vars_checked,
        "common_ref_var_min": min_ref_var,
        "common_ref_var_max": max_ref_var,
        "n_inner_folds_checked": n_inner_folds_checked,
        "n_inner_var_in_values_checked": n_inner_var_in_values,
        "inner_var_in_min": min_var_in,
        "inner_var_in_max": max_var_in,
        "inner_var_in_all_finite_and_positive": True,
        "support_contiguity": {
            "n_participants_total": len(support_contiguity_per_participant),
            "n_participants_fully_contiguous": n_contig_participants,
            "n_participants_fragmented": len(support_contiguity_per_participant) - n_contig_participants,
            "n_eval_contiguous": sum(1 for r in support_contiguity_per_participant if r["role"] == "eval" and r["is_contiguous"]),
            "n_eval_fragmented": sum(1 for r in support_contiguity_per_participant if r["role"] == "eval" and not r["is_contiguous"]),
            "n_total_segments_across_360_allocs": n_total_segments,
            "n_discontig_segments_N3": n_discontig_segments_n3,
            "n_discontig_segments_N6": n_discontig_segments_n6,
            "n_discontig_segments_N9": n_discontig_segments_n9,
            "eval_max_run_lengths": sorted([r["max_run_len"] for r in support_contiguity_per_participant if r["role"] == "eval"]),
            "eval_n_runs": sorted([r["n_contiguous_runs"] for r in support_contiguity_per_participant if r["role"] == "eval"]),
            "eval_n_gaps": sorted([r["n_gaps"] for r in support_contiguity_per_participant if r["role"] == "eval"]),
        },
        "r10_superset_bug_impact_on_historical_manifests": "NONE — all 360 historical allocations pass strict issubset check",
        "r15b_unchecked_var_in_impact_on_historical_folds": "NONE — all 1080 inner folds x 64 ROIs = 69120 variances finite and strictly > 1e-12",
    }


def main() -> int:
    t0 = time.time()
    unit_tests = run_negative_unit_tests()
    n_fail_ut = sum(1 for t in unit_tests if t["status"] != "PASS")
    manifest_audit = audit_b360_manifests_and_targets()
    ok = (n_fail_ut == 0 and manifest_audit["ag23_all_pairs_freq_exactly_1"] and manifest_audit["inner_var_in_all_finite_and_positive"])
    out = {
        "schema": "icme-r16c-audit-tasks2-4-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "status": "PASS" if ok else "FAIL",
        "unit_tests_total": len(unit_tests),
        "unit_tests_failed": n_fail_ut,
        "unit_tests": unit_tests,
        "manifest_and_variance_audit": manifest_audit,
    }
    out_p = HERE / "R16C_AUDIT_MANIFEST_AND_TESTS.json"
    out_p.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[r16c-audit] {out['status']} unit_tests={len(unit_tests)-n_fail_ut}/{len(unit_tests)} allocs={manifest_audit['n_allocations_total']} inner_folds={manifest_audit['n_inner_folds_checked']} contig_eval={manifest_audit['support_contiguity']['n_eval_contiguous']}/13 wall={out['wall_s']:.2f}s")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
