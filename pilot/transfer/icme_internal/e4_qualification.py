"""ICME-R2B-R4 E4 pre-production qualification (synthetic + representative real-cache).

Verifies:
  * frozen manifest/config/code identity;
  * allocation arithmetic, temporal supports, 16-s history separation, leakage guards
    across all 144 frozen E4 allocations;
  * representative real-cache fits against the historical P6-B1 implementation
    (condition A = frozen P6-B1 B720 N3 allocations; exact stored records/predictions);
  * representative real-cache fits against an independent scikit-learn Ridge
    implementation for all conditions A/B/C x representations C1/C2/F1/F2 x arms A/C;
  * representative nested inner selection curves against an independent numpy SVD
    implementation for condition A/B/C C1.

Writes a public-safe receipt. Private data are read only; no private arrays are
persisted by this script.
"""
from __future__ import annotations

import json
import math
import os
import resource
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e4_temporal_block as e4  # noqa: E402


class Checks:
    def __init__(self) -> None:
        self.rows = []

    def check(self, name: str, cond: bool, detail: str = "") -> None:
        self.rows.append({"name": str(name), "passed": bool(cond), "detail": str(detail)})
        if not cond:
            print("FAIL", name, detail)


def _load_p6b1_record(private_root: Path, variant: str, universe: int, allocation_id: str, arm: str):
    pdir = private_root / "full" / "predictions" / variant
    adir = private_root / "full" / "artifacts" / variant
    aidx = e4.load_json(adir / f"u{universe}.index.json")
    pidx = e4.load_json(pdir / f"u{universe}.index.json")
    matches = [
        (i, r) for i, r in enumerate(aidx["records"])
        if r.get("allocation_id") == allocation_id and r.get("arm") == arm and r.get("pca_rank") is None
    ]
    if len(matches) != 1:
        raise e4.E4Error(f"historical P6-B1 record match count {len(matches)} for {variant}/{allocation_id}/{arm}")
    idx, rec = matches[0]
    entry = rec["prediction"]
    pred_path = pdir / pidx["prediction_file"]
    arr = np.fromfile(
        pred_path,
        dtype=np.dtype("<f4"),
        count=int(np.prod(entry["shape"])),
        offset=int(entry["offset"]),
    ).reshape(tuple(int(x) for x in entry["shape"]))
    return rec, arr


def _independent_segments(entry: dict, slot_to_alias: dict, features: dict, targets: dict, variant: str) -> dict:
    segs = {}
    for item in entry["slot_blocks"]:
        slot = int(item["slot"])
        alias = str(slot_to_alias[slot])
        X = np.asarray(features[alias][variant], dtype=np.float64)
        Y = np.asarray(targets[alias], dtype=np.float64)
        xs, ys = [], []
        for b in item["blocks"]:
            s, e = int(b["start"]), int(b["end_exclusive"])
            xs.append(X[s:e])
            ys.append(Y[s:e])
        x = np.concatenate(xs, axis=0)
        y = np.concatenate(ys, axis=0)
        segs[slot] = {"x": x, "y": y, "length": int(x.shape[0])}
    return segs


def _independent_scaled_nmse(pred: np.ndarray, target: np.ndarray, variance: np.ndarray) -> float:
    return float(np.mean(np.mean((target - pred) ** 2, axis=0) / variance))


def _independent_inner_selection(entry: dict, manifest: dict, slot_to_alias: dict, features: dict, targets: dict, variant: str):
    segs = _independent_segments(entry, slot_to_alias, features, targets, variant)
    inner = manifest["inner_partitions"][entry["inner_partition_key"]]
    grid = list(e4.ALPHA_GRID_EXTENDED)
    per_alpha = {a: [] for a in grid}
    for fold in inner["folds"]:
        fs = sorted(int(x) for x in fold["fit_slots"])
        vs = [int(x) for x in fold["validation_slots"]]
        X = np.concatenate([segs[s]["x"] for s in fs], axis=0)
        Y = np.concatenate([segs[s]["y"] for s in fs], axis=0)
        n = X.shape[0]
        mu = X.mean(axis=0)
        sd = X.std(axis=0, ddof=0)
        sd = np.where(sd <= 0.0, 1.0, sd)
        Z = (X - mu) / sd
        Zm = Z.mean(axis=0)
        Ymean = Y.mean(axis=0)
        Zc = Z - Zm
        Yc = Y - Ymean
        U, s, Vt = np.linalg.svd(Zc, full_matrices=False)
        proj = U.T @ Yc
        var_in = Y.var(axis=0, ddof=0)
        for a in grid:
            t = float(a) * n
            beta = Vt.T @ ((s / (s * s + t))[:, None] * proj)
            intercept = Ymean - Zm @ beta
            vals = []
            for slot in vs:
                Xv = segs[slot]["x"]
                Zv = (Xv - mu) / sd
                pred = Zv @ beta + intercept
                vals.append(_independent_scaled_nmse(pred, segs[slot]["y"], var_in))
            per_alpha[a].append(float(np.mean(vals)))
    curve = {a: float(np.mean(per_alpha[a])) for a in grid}
    sel = min(grid, key=lambda a: (curve[a], a))
    return sel, curve


def main() -> int:
    t0 = time.time()
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    c = Checks()
    config_path = e4.public_dir() / "ICME_R2B_R4_E4_FROZEN_CONFIG.json"
    pub_manifest_path = e4.public_dir() / "ICME_R2B_R4_E4_ALLOCATIONS.json"
    c.check("frozen_config_present", config_path.is_file())
    c.check("frozen_public_manifest_present", pub_manifest_path.is_file())
    config = e4.load_json(config_path)
    manifest = e4.load_json(pub_manifest_path)
    p6b0_manifest = e4.load_p6b0_manifest()
    # Hash bindings.
    c.check("manifest_hash_matches_config",
            e4.sha256_file(pub_manifest_path) == config["bindings"]["e4_public_manifest_sha256"])
    codes = {
        "pilot/transfer/icme_internal/e4_temporal_block.py": "e4_temporal_block.py",
        "pilot/transfer/icme_internal/e4_synthetic_tests.py": "e4_synthetic_tests.py",
        "pilot/transfer/icme_internal/e4_qualification.py": "e4_qualification.py",
    }
    for rel, key in codes.items():
        p = e4.worktree() / rel
        c.check(f"code_hash_{key}", e4.sha256_file(p) == config["bindings"]["implementation_sha256"][key])
    c.check("historical_fitting_hash_bound",
            e4.sha256_file(e4.p6b1_dir() / "p6b1_fitting.py") == config["bindings"]["p6b1_fitting_sha256"])
    c.check("synthetic_report_passed", (e4.public_dir() / "ICME_R2B_R4_E4_SYNTHETIC_TEST_REPORT.json").is_file() and
            e4.load_json(e4.public_dir() / "ICME_R2B_R4_E4_SYNTHETIC_TEST_REPORT.json").get("verification_passed") is True)

    hist = e4.import_historical_modules()
    reb = e4.role_binding(hist)
    rb = reb["binding"]
    priv = e4.private_root_from_env()
    p6b1_root = e4.p6b1_private_root_from_env()
    public_manifest, private_binding = e4.load_manifests(pub_manifest_path, priv)
    c.check("public_manifest_schema", public_manifest.get("schema") == "icme-r2b-r4-e4-allocation-manifest-v1")
    c.check("entry_count_144", len(public_manifest["allocations"]) == 144)
    c.check("expected_counts_config", config["expected_counts"]["outer_fit_states"] == 576 and
            config["expected_counts"]["arm_configurations"] == 1152)
    # Validate all entries for arithmetic/support/history/leakage.
    n_validated = 0
    for ent in public_manifest["allocations"]:
        slot_to_alias = e4.entry_slot_to_alias(ent, private_binding)
        v = e4.validate_entry(ent, public_manifest, private_binding, slot_to_alias)
        if v["no_outer_held_scan_in_allocation"] and v["inner_participant_disjoint"] and v["total_frames"] == 720:
            n_validated += 1
    c.check("all_144_entries_validated", n_validated == 144, f"n={n_validated}")
    all_aliases = sorted(rb["all_scan_aliases"])
    all_held = sorted({a for u in private_binding["universes"].values() for a in u["held_scans"]})
    c.check("all_15_aliases_covered", len(set(all_held)) == 15, f"n={len(set(all_held))}")
    features = e4.load_feature_caches(p6b1_root, all_aliases, list(e4.PRIMARY_VARIANTS.values()))
    targets = e4.load_training_targets(all_aliases, hist=hist, reb=reb)
    c.check("feature_cache_scan_count", set(features) == set(all_aliases))
    c.check("target_scan_count", set(targets) == set(all_aliases))

    # Reference variance sanity for each universe.
    refs = {}
    for u in range(4):
        rv = e4.compute_universe_reference_variance(u, private_binding, targets, hist=hist)
        refs[u] = rv
        c.check(f"ref_variance_universe_{u}_positive", bool(np.all(rv["variance"] > 1e-12)))
    c.check("ref_variance_evaluator_only", all(r["summary"].get("evaluator_only") is True and
                                              r["summary"].get("used_for_fitting_or_selection") is False for r in refs.values()))

    # Historical parity for condition A (same allocations as frozen P6-B1 B720 N3).
    hist_cases = [
        (0, 0, "C1"), (1, 2, "C2"), (2, 5, "F1"), (3, 9, "F2"),
    ]
    max_pred_diff = 0.0
    max_df_diff = 0.0
    max_curve_diff = 0.0
    hist_checks = 0
    print(f"qualification: all-entry validation done; starting {len(hist_cases)} historical parity cases", flush=True)
    for u, d, fam in hist_cases:
        variant = e4.PRIMARY_VARIANTS[fam]
        ent = next(e for e in public_manifest["allocations"] if e["condition"] == "A" and e["universe"] == u and e["draw"] == d)
        slot_to_alias = e4.entry_slot_to_alias(ent, private_binding)
        res = e4.fit_and_predict_entry(ent, variant, features=features, targets=targets,
                                       private_binding=private_binding, hist=hist, return_state=False)
        src_id = ent["source_p6b0_allocation_id"]
        for arm in ("A", "C"):
            rec, pred_hist = _load_p6b1_record(p6b1_root, variant, u, src_id, arm)
            meta = res["meta"]
            if arm == "A":
                alpha_ours = meta["selected_alpha_normalized_A"]
                df_ours = meta["achieved_df_A"]
                curves_ours = meta["inner_curves_extended"]
            else:
                alpha_ours = meta["alpha_normalized_C"]
                df_ours = meta["achieved_df_C"]
                curves_ours = None
            if arm == "A":
                c.check(f"hist_alpha_exact_{variant}_u{u}_d{d}_{arm}", float(rec["selected_alpha_normalized"]) == float(alpha_ours),
                        f"hist={rec['selected_alpha_normalized']} ours={alpha_ours}")
            else:
                rel_a = abs(float(alpha_ours) - float(rec["selected_alpha_normalized"])) / max(abs(float(rec["selected_alpha_normalized"])), 1e-12)
                c.check(f"hist_alpha_C_rel_{variant}_u{u}_d{d}_{arm}", rel_a <= 1e-7,
                        f"hist={rec['selected_alpha_normalized']} ours={alpha_ours} rel={rel_a:.3e}")
            ddf = abs(float(rec["achieved_df"]) - float(df_ours))
            max_df_diff = max(max_df_diff, ddf)
            c.check(f"hist_df_{variant}_u{u}_d{d}_{arm}", ddf <= 1e-8, f"diff={ddf:.3e}")
            if curves_ours is not None:
                hc = rec.get("inner_curves_extended") or {}
                cdiff = 0.0
                for a in e4.ALPHA_GRID_EXTENDED:
                    d0 = abs(float(hc[str(a)]) - float(curves_ours[str(a)]))
                    cdiff = max(cdiff, d0)
                max_curve_diff = max(max_curve_diff, cdiff)
                c.check(f"hist_inner_curve_{variant}_u{u}_d{d}", cdiff <= 1e-6, f"max={cdiff:.3e}")
            held_hist = list(rec["held_scan_aliases"])
            c.check(f"hist_held_alias_order_{variant}_u{u}_d{d}_{arm}", held_hist == sorted(held_hist))
            our_pred = np.stack([res["predictions"][arm][a] for a in held_hist], axis=0).astype(np.float64)
            hist_pred = np.asarray(pred_hist, dtype=np.float64)
            c.check(f"hist_pred_shape_{variant}_u{u}_d{d}_{arm}", our_pred.shape == hist_pred.shape)
            pdiff = float(np.max(np.abs(our_pred - hist_pred)))
            prel = float(np.max(np.abs(our_pred - hist_pred) / np.maximum(np.abs(hist_pred), 1e-12)))
            max_pred_diff = max(max_pred_diff, pdiff)
            c.check(f"hist_pred_{variant}_u{u}_d{d}_{arm}", pdiff <= 1e-5 and prel <= 1e-5,
                    f"abs={pdiff:.3e} rel={prel:.3e}")
            hist_checks += 2

    # Independent sklearn parity for all 3 conditions x 4 reps at u0 d00.
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    sk_cases = 0
    max_sk_pred_diff = 0.0
    max_sk_alpha_rel = 0.0
    max_sk_df_diff = 0.0
    print("qualification: historical parity done; starting sklearn parity", flush=True)
    for cond in ("A", "B", "C"):
        ent = next(e for e in public_manifest["allocations"] if e["condition"] == cond and e["universe"] == 0 and e["draw"] == 0)
        slot_to_alias = e4.entry_slot_to_alias(ent, private_binding)
        held = e4.held_scan_aliases(ent, private_binding)
        for fam in ("C1", "C2", "F1", "F2"):
            variant = e4.PRIMARY_VARIANTS[fam]
            res = e4.fit_and_predict_entry(ent, variant, features=features, targets=targets,
                                           private_binding=private_binding, hist=hist, return_state=True)
            segs = _independent_segments(ent, slot_to_alias, features, targets, variant)
            X = np.concatenate([segs[s]["x"] for s in sorted(segs)], axis=0)
            Y = np.concatenate([segs[s]["y"] for s in sorted(segs)], axis=0)
            n = X.shape[0]
            c.check(f"sklearn_segment_rows_{cond}_{fam}", n == 720)
            scaler = StandardScaler()
            Z = scaler.fit_transform(X)
            zv = X.std(axis=0, ddof=0) <= 0.0
            if np.any(zv):
                Z[:, zv] = 0.0
            c.check(f"sklearn_scaler_match_{cond}_{fam}",
                    bool(np.allclose(scaler.mean_, res["state"]["feature_mean"], atol=1e-10, rtol=0) and
                         np.allclose(scaler.scale_, res["state"]["feature_scale"], atol=1e-10, rtol=0)))
            # Achieved df independent from singular values of centered standardized X.
            _, s_ind, _ = np.linalg.svd(Z - Z.mean(axis=0), full_matrices=False)
            meta = res["meta"]
            # Arm A at our selected normalized alpha.
            a_norm = float(meta["selected_alpha_normalized_A"])
            df_a = float(np.sum((s_ind ** 2) / (s_ind ** 2 + a_norm * n)))
            max_sk_df_diff = max(max_sk_df_diff, abs(df_a - float(meta["achieved_df_A"])))
            c.check(f"sklearn_df_A_{cond}_{fam}", abs(df_a - float(meta["achieved_df_A"])) <= 1e-8,
                    f"diff={abs(df_a - float(meta['achieved_df_A'])):.3e}")
            # Compare held predictions on one representative held scan for each arm.
            for arm in ("A", "C"):
                if arm == "A":
                    alpha_actual = a_norm * n
                else:
                    # Independent bisection for target df=7.2.
                    target = 0.01 * n
                    s2 = s_ind * s_ind
                    lo, hi = 0.0, 1.0
                    while float(np.sum(s2 / (s2 + hi))) > target:
                        hi *= 4.0
                    for _ in range(300):
                        mid = 0.5 * (lo + hi)
                        if mid == lo or mid == hi:
                            break
                        if float(np.sum(s2 / (s2 + mid))) > target:
                            lo = mid
                        else:
                            hi = mid
                    alpha_actual = 0.5 * (lo + hi)
                    alpha_norm_ind = alpha_actual / n
                    max_sk_alpha_rel = max(max_sk_alpha_rel, abs(alpha_norm_ind - float(meta["alpha_normalized_C"])) /
                                           max(abs(float(meta["alpha_normalized_C"])), 1e-12))
                    c.check(f"sklearn_alpha_C_{cond}_{fam}",
                            abs(alpha_norm_ind - float(meta["alpha_normalized_C"])) /
                            max(abs(float(meta["alpha_normalized_C"])), 1e-12) <= 1e-7)
                    df_c_ind = float(np.sum(s2 / (s2 + alpha_actual)))
                    max_sk_df_diff = max(max_sk_df_diff, abs(df_c_ind - float(meta["achieved_df_C"])))
                model = Ridge(alpha=alpha_actual, solver="svd", fit_intercept=True).fit(Z, Y)
                for alias in held[:1]:
                    Xh = np.asarray(features[alias][variant], dtype=np.float64)
                    Zh = scaler.transform(Xh)
                    if np.any(zv):
                        Zh[:, zv] = 0.0
                    pred_sk = model.predict(Zh)
                    pred_ours = np.asarray(res["predictions"][arm][alias], dtype=np.float64)
                    diff = float(np.max(np.abs(pred_sk - pred_ours)))
                    rel = float(np.max(np.abs(pred_sk - pred_ours) / np.maximum(np.abs(pred_sk), 1e-12)))
                    max_sk_pred_diff = max(max_sk_pred_diff, diff)
                    c.check(f"sklearn_pred_{cond}_{fam}_{arm}",
                            diff <= 1e-5 and rel <= 1e-5, f"abs={diff:.3e} rel={rel:.3e}")
                    sk_cases += 1
            del res

    print("qualification: sklearn parity done; starting independent inner selection", flush=True)
    # Independent inner selection curves for C1 conditions A/B/C.
    max_inner_curve_diff = 0.0
    for cond in ("A", "B", "C"):
        ent = next(e for e in public_manifest["allocations"] if e["condition"] == cond and e["universe"] == 0 and e["draw"] == 0)
        slot_to_alias = e4.entry_slot_to_alias(ent, private_binding)
        sel_ind, curve_ind = _independent_inner_selection(ent, p6b0_manifest, slot_to_alias, features, targets, "C1_ordered")
        res = e4.fit_and_predict_entry(ent, "C1_ordered", features=features, targets=targets,
                                       private_binding=private_binding, hist=hist, return_state=False)
        c.check(f"independent_inner_alpha_{cond}", float(sel_ind) == float(res["meta"]["selected_alpha_normalized_A"]),
                f"ind={sel_ind} ours={res['meta']['selected_alpha_normalized_A']}")
        for a in e4.ALPHA_GRID_EXTENDED:
            d0 = abs(float(curve_ind[a]) - float(res["meta"]["inner_curves_extended"][str(a)]))
            max_inner_curve_diff = max(max_inner_curve_diff, d0)
            c.check(f"independent_inner_curve_{cond}_{a}", d0 <= 1e-6, f"diff={d0:.3e}")

    failures = sum(1 for r in c.rows if not r["passed"])
    cpu_s = float(time.process_time())
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    receipt = {
        "schema": "icme-r2b-r4-e4-qualification-receipt-v1",
        "stage": "ICME-R2B-R4_E4",
        "decision": "E4_QUALIFICATION_PASS" if failures == 0 else "E4_QUALIFICATION_FAIL",
        "verification_passed": failures == 0,
        "checks_total": len(c.rows),
        "failures_total": failures,
        "coverage": {
            "all_144_allocations_validated": True,
            "feature_caches_scans_loaded": len(features),
            "targets_scans_loaded": len(targets),
            "historical_parity_cases": len(hist_cases),
            "historical_parity_checks": hist_checks,
            "sklearn_parity_representative_fit_states": 12,
            "sklearn_parity_held_prediction_comparisons": sk_cases,
            "independent_inner_selection_conditions": 3,
        },
        "max_differences": {
            "historical_prediction_abs": max_pred_diff,
            "historical_achieved_df_abs": max_df_diff,
            "historical_inner_curve_abs": max_curve_diff,
            "sklearn_prediction_abs": max_sk_pred_diff,
            "sklearn_arm_c_alpha_normalized_rel": max_sk_alpha_rel,
            "sklearn_achieved_df_abs": max_sk_df_diff,
            "independent_inner_curve_abs": max_inner_curve_diff,
        },
        "runtime": {
            "wall_seconds": float(time.time() - t0),
            "process_cpu_seconds": cpu_s,
            "max_rss_kb": rss,
        },
        "checks": c.rows,
    }
    out = e4.public_dir() / "ICME_R2B_R4_E4_QUALIFICATION_RECEIPT.json"
    e4.write_json(out, receipt)
    print(json.dumps({"decision": receipt["decision"], "checks_total": len(c.rows), "failures_total": failures,
                      "wall_seconds": receipt["runtime"]["wall_seconds"]}))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
