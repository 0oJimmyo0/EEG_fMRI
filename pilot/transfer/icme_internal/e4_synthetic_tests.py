"""ICME-R2B-R4 E4 synthetic regression tests (no real data access).

Run from anywhere with the repository worktree present. Writes a public-safe
report JSON. Exits nonzero on any failed check.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e4_temporal_block as e4  # noqa: E402


class Checks:
    def __init__(self) -> None:
        self.rows = []

    def check(self, name: str, condition: bool, detail: str = "") -> None:
        self.rows.append({"name": name, "passed": bool(condition), "detail": str(detail)})

    def close(self, name: str, a: float, b: float, atol: float, rtol: float = 0.0) -> None:
        ok = bool(np.isclose(float(a), float(b), atol=atol, rtol=rtol))
        self.check(name, ok, f"a={float(a):.17g} b={float(b):.17g} atol={atol} rtol={rtol}")


def _synthetic_binding() -> dict:
    universes = {}
    for u in range(e4.UNIVERSES):
        slots = [{"slot": s, "fit_scan_alias": f"syn_fit_{u}_{s}"} for s in range(9)]
        held = [f"syn_held_{u}_{j}" for j in range(3)]
        universes[str(u)] = {
            "fit_participants": [f"p{u}_{s}" for s in range(9)],
            "held_participants": [f"h{u}_{j}" for j in range(3)],
            "fit_scans": [f"syn_fit_{u}_{s}" for s in range(9)],
            "held_scans": held,
            "slots": slots,
        }
    return {
        "schema": "icme-r2b-r4-e4-private-role-binding-v1",
        "scan_alias_to_participant_alias": {},
        "participant_aliases_sorted": [f"participant_{i:03d}" for i in range(12)],
        "universes": universes,
    }


def _synthetic_data(binding: dict, entry: dict, dim: int = 16, seed: int = 7):
    rng = np.random.default_rng(seed)
    features, targets = {}, {}
    aliases = set()
    for u in range(e4.UNIVERSES):
        aliases.update(binding["universes"][str(u)]["fit_scans"])
        aliases.update(binding["universes"][str(u)]["held_scans"])
    for i, alias in enumerate(sorted(aliases)):
        # Persistent training-role-like signal + noise; held scans use same generative map.
        X = rng.normal(size=(e4.SUPPORT_COUNT, dim)).astype(np.float64)
        W = rng.normal(size=(dim, 64))
        b = rng.normal(size=(64,))
        Y = X @ W + 0.4 * rng.normal(size=(e4.SUPPORT_COUNT, 64)) + b
        features[alias] = {"C1_ordered": X, "C2_ordered": X, "F1_ordered": X, "F2_ordered": X}
        targets[alias] = Y
    return features, targets


def main() -> int:
    t0 = time.time()
    c = Checks()
    manifest = e4.load_p6b0_manifest()
    # 1. Allocation manifest structural tests (when frozen public manifest exists).
    pub_path = e4.public_dir() / "ICME_R2B_R4_E4_ALLOCATIONS.json"
    if pub_path.is_file():
        pub = e4.load_json(pub_path)
        entries = pub["allocations"]
        c.check("manifest_entry_count", len(entries) == 144, f"n={len(entries)}")
        c.check("manifest_budget_exact", all(int(e["total_frames"]) == 720 for e in entries))
        by_key = {(e["condition"], e["universe"], e["draw"]): e for e in entries}
        ok_ab = True
        ok_pos = True
        ok_geom = True
        ok_rotate = True
        for u in range(e4.UNIVERSES):
            for d in range(e4.DRAWS):
                a = by_key[("A", u, d)]
                b = by_key[("B", u, d)]
                cc = by_key[("C", u, d)]
                if a["sorted_slots"] != b["sorted_slots"]:
                    ok_ab = False
                bc = {name: 0 for name in e4.POSITION_NAMES}
                ccounts = {name: 0 for name in e4.POSITION_NAMES}
                for seg in b["slot_blocks"]:
                    for blk in seg["blocks"]:
                        bc[blk["position"]] += 1
                for seg in cc["slot_blocks"]:
                    for blk in seg["blocks"]:
                        ccounts[blk["position"]] += 1
                if bc != {name: 3 for name in e4.POSITION_NAMES} or ccounts != bc:
                    ok_pos = False
                for cond in ("A", "B", "C"):
                    e = by_key[(cond, u, d)]
                    for seg in e["slot_blocks"]:
                        blocks = seg["blocks"]
                        try:
                            e4.validate_block_geometry(blocks, require_position_triplet=(cond == "B"))
                        except Exception:
                            ok_geom = False
        for slot in range(9):
            for name in e4.POSITION_NAMES:
                cnt = 0
                for d in range(e4.DRAWS):
                    for seg in by_key[("C", 0, d)]["slot_blocks"]:
                        if int(seg["slot"]) == slot:
                            cnt += sum(1 for blk in seg["blocks"] if blk["position"] == name)
                if cnt != 4:
                    ok_rotate = False
        c.check("manifest_A_B_share_participants", ok_ab)
        c.check("manifest_B_C_position_balance", ok_pos)
        c.check("manifest_block_support_and_history_disjoint", ok_geom)
        c.check("manifest_C_balanced_rotation", ok_rotate)
        # Independent public manifest re-derivation from frozen P6B0 manifest.
        rebuilt = e4.build_public_manifest()
        c.check("manifest_exact_rederivation", rebuilt == pub)
    else:
        c.check("manifest_file_present", False, "run freeze script first")

    # 2. History overlap detection and positivity.
    bad = [e4._block_entry("contiguous", 0, 80), e4._block_entry("contiguous", 7, 80)]
    raised = False
    try:
        e4.validate_block_geometry(bad, require_position_triplet=False)
    except e4.E4Error:
        raised = True
    c.check("history_overlap_detection_raises", raised)
    good = [e4._block_entry("early", 0, 80), e4._block_entry("middle", 88, 80)]
    h = e4.history_overlap_rows(0, 80, 88)
    c.check("history_disjoint_exact_boundary", not h["history_overlap"] and h["frame_start_difference"] == 9)
    h2 = e4.history_overlap_rows(0, 80, 86)
    c.check("history_overlap_one_frame_short", h2["history_overlap"])

    # 3. Ridge / StandardScaler equivalence with sklearn on synthetic data.
    hist = e4.import_historical_modules()
    fit = hist["fitting"]
    rng = np.random.default_rng(1234)
    X = rng.normal(size=(60, 8))
    X[:, 3] = 2.5  # zero variance column
    Y = rng.normal(size=(60, 3))
    alpha_norm = 3.0
    n = X.shape[0]
    state = fit.prepare_design_state(X, Y, pca_rank=None)
    params = fit.ridge_params(state, alpha_norm * n)
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler()
    Z = sc.fit_transform(X)
    Z[:, 3] = 0.0  # sklearn zero-variance column becomes 0 with scale_=1
    model = Ridge(alpha=alpha_norm * n, solver="svd", fit_intercept=True)
    model.fit(Z, Y)
    pred_np = fit.predict_params(state, params, X)
    pred_sk = model.predict(Z)
    c.check("sklearn_scaler_mean_match", bool(np.allclose(sc.mean_, state["feature_mean"], atol=1e-10, rtol=0)))
    c.check("sklearn_scaler_scale_match", bool(np.allclose(sc.scale_, state["feature_scale"], atol=1e-10, rtol=0)))
    c.check("sklearn_ridge_prediction_match", bool(np.allclose(pred_np, pred_sk, atol=1e-8, rtol=1e-8)),
            f"max_abs={float(np.max(np.abs(pred_np - pred_sk))):.3e}")
    c.check("sklearn_ridge_coef_match", bool(np.allclose(params["coef"], model.coef_.T, atol=1e-8, rtol=1e-8)))
    c.check("sklearn_ridge_intercept_match", bool(np.allclose(params["intercept"], model.intercept_, atol=1e-8, rtol=0)))
    # PCA path check.
    state_p = fit.prepare_design_state(X, Y, pca_rank=4)
    params_p = fit.ridge_params(state_p, alpha_norm * n)
    pred_p = fit.predict_params(state_p, params_p, X)
    from sklearn.decomposition import PCA
    scaler2 = StandardScaler().fit(X)
    Z2 = scaler2.transform(X)
    Z2[:, 3] = 0.0
    pca = PCA(n_components=4, svd_solver="full").fit(Z2)
    S = pca.transform(Z2)
    model2 = Ridge(alpha=alpha_norm * n, solver="svd", fit_intercept=True).fit(S, Y)
    c.check("sklearn_pca_path_match", bool(np.allclose(pred_p, model2.predict(S), atol=1e-7, rtol=1e-7)))

    # 4. Fixed effective-df bisection target.
    target = 7.2
    sol = fit.solve_alpha_actual_for_df(state["singular_values"], target)
    c.check("fixed_df_target_rel_error", sol["target_rel_error"] <= 1e-6, f"rel={sol['target_rel_error']:.3e}")
    m = fit.fixed_df_mapping({"singular_values": state["singular_values"], "n_train": 720}, 0.01)
    c.close("fixed_df_720_target_df", m["target_df"], 7.2, 1e-12)

    # 5. Synthetic segment/leakage/inner-selection/fit pipeline tests on frozen manifest entries.
    binding = _synthetic_binding()
    entries = public_by = e4.build_public_manifest()["allocations"] if pub_path.is_file() else []
    # Build public manifest if absent avoids real private data and writes nothing.
    if not entries:
        entries = e4.build_public_manifest()["allocations"]
    sel_entries = [
        next(e for e in entries if e["condition"] == cond and e["universe"] == 0 and e["draw"] == 0)
        for cond in ("A", "B", "C")
    ]
    for ent in sel_entries:
        slot_to_alias = e4.entry_slot_to_alias(ent, binding)
        e4.validate_entry(ent, manifest, binding, slot_to_alias)
        c.check(f"validate_entry_{ent['condition']}", True)
    features, targets = _synthetic_data(binding, sel_entries[0], dim=12)
    # Exact segment sizes and block ordering.
    for ent in sel_entries:
        segs = e4.build_segments(ent, e4.entry_slot_to_alias(ent, binding), features, targets, "C1_ordered")
        c.check(f"segment_total_720_{ent['condition']}", sum(s["length"] for s in segs.values()) == 720)
        if ent["condition"] == "B":
            ok_order = all([b["position"] for b in s["blocks"]] == list(e4.POSITION_NAMES) for s in segs.values())
            c.check("synthetic_B_block_order", ok_order)
        if ent["condition"] == "C":
            c.check("synthetic_C_nine_slots", len(segs) == 9)
    # Run a small fit on one A/B/C entry, checking alpha grid/df/arm semantics.
    results = {}
    for ent in sel_entries:
        res = e4.fit_and_predict_entry(
            ent, "C1_ordered", features=features, targets=targets,
            private_binding=binding, hist=hist, return_state=True,
        )
        results[ent["condition"]] = res
        meta = res["meta"]
        c.check(f"fit_{ent['condition']}_rowcount_720", meta["n_fit_rows"] == 720)
        c.check(f"fit_{ent['condition']}_armA_alpha_on_grid", any(abs(meta["selected_alpha_normalized_A"] - a) < 1e-15 for a in e4.ALPHA_GRID_EXTENDED))
        c.check(f"fit_{ent['condition']}_armC_df_rel", abs(meta["achieved_df_C"] - 7.2) / 7.2 <= 1e-6,
                f"rel={abs(meta['achieved_df_C'] - 7.2) / 7.2:.3e}")
        c.check(f"fit_{ent['condition']}_pred_shape", all(p.shape == (e4.SUPPORT_COUNT, 64) for p in res["predictions"]["A"].values()))
        c.check(f"fit_{ent['condition']}_inner_curves_13", len(meta["inner_curves_extended"]) == 13)
        # Manual independent inner selection on first inner fold for C1 to verify curve semantics.
    # Leakage test: perturbing outer-held targets must not change fitted parameters/predictions.
    ent = sel_entries[0]
    held_alias = binding["universes"]["0"]["held_scans"][0]
    targets_pert = {k: v.copy() for k, v in targets.items()}
    targets_pert[held_alias] = targets_pert[held_alias] + 1000.0
    res2 = e4.fit_and_predict_entry(
        ent, "C1_ordered", features=features, targets=targets_pert,
        private_binding=binding, hist=hist, return_state=False,
    )
    c.check("held_target_perturbation_does_not_change_fit",
            bool(np.array_equal(results["A"]["parameters"]["A"]["coef"], res2["parameters"]["A"]["coef"]) and
                 np.array_equal(results["A"]["parameters"]["C"]["coef"], res2["parameters"]["C"]["coef"])))
    # Train-only normalization test: outer fit standardization equals train-only fit of allocated rows.
    segs = e4.build_segments(ent, e4.entry_slot_to_alias(ent, binding), features, targets, "C1_ordered")
    X_outer, _ = fit._concat_slots(segs, sorted(segs))
    st = fit.prepare_design_state(X_outer, targets[held_alias][:0].reshape(0, 64) if False else fit._concat_slots(segs, sorted(segs))[1])
    c.check("outer_scaler_matches_allocated_rows",
            bool(np.allclose(st["feature_mean"], results["A"]["state"]["feature_mean"], atol=1e-12, rtol=0)))

    # 6. ESS and effective-rank sanity.
    t = np.arange(200, dtype=float)
    const = np.ones((200, 3))
    ess_const = e4.ess_k10_timeseries_matrix(const)
    c.check("ess_constant_flagged", ess_const["constant_roi_count"] == 3 and not np.isfinite(ess_const["ess_mean_nonconstant"]))
    ar = np.zeros((300, 1))
    for i in range(1, 300):
        ar[i, 0] = 0.5 * ar[i - 1, 0] + np.random.default_rng(i).normal()
    ess_ar = e4.ess_k10_timeseries_matrix(ar)
    c.check("ess_positive_autocorr_tau_gt_1", float(ess_ar["tau_clamped"][0]) > 1.0)
    er = e4.effective_rank_summary(np.array([5.0, 3.0, 1.0]), 10)
    c.check("effective_rank_pr_erank_positive", er["participation_ratio"] > 1 and er["entropy_erank"] > 1)

    # 7. Metric summary exact means.
    arr = np.arange(144, dtype=float).reshape(12, 12)
    s = e4.summarize_condition_metric(arr)
    c.close("summary_condition_mean", s["condition_mean"], float(arr.mean()), 1e-12)
    c.check("summary_sorted_values", np.all(np.diff(s["condition_participant_values_sorted_anonymized"]) >= 0))
    c.close("summary_per_draw_first", s["per_draw_condition_mean"][0], float(arr.mean(axis=1)[0]), 1e-12)

    failures = sum(1 for r in c.rows if not r["passed"])
    report = {
        "schema": "icme-r2b-r4-e4-synthetic-test-report-v1",
        "stage": "ICME-R2B-R4_E4",
        "checks_total": len(c.rows),
        "failures_total": failures,
        "verification_passed": failures == 0,
        "checks": c.rows,
        "runtime": {
            "wall_seconds": float(time.time() - t0),
        },
    }
    out = e4.public_dir() / "ICME_R2B_R4_E4_SYNTHETIC_TEST_REPORT.json"
    e4.write_json(out, report)
    print(json.dumps({"checks_total": len(c.rows), "failures_total": failures, "passed": failures == 0}))
    for r in c.rows:
        if not r["passed"]:
            print("FAIL", r["name"], r["detail"])
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
