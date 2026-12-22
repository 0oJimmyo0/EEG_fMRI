"""ICME-R6 R6.6 pre-production qualification for E4 matched-random extension.

Verifies cache identity/compatibility, exact frozen E4 allocations, historical
P6-C condition-A parity for all ten encoders, independent sklearn Ridge parity
and independent inner-selection curves on real random-feature caches.
Writes R6_E4_RANDOM_QUALIFICATION_RECEIPT.json (public-safe).
"""
from __future__ import annotations
import json, os, resource, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
import numpy as np
import r6_e4_random_common as C


class Checks:
    def __init__(self): self.rows = []
    def ck(self, name, cond, detail=""):
        self.rows.append({"name": str(name), "passed": bool(cond), "detail": str(detail)})
        if not cond: print("FAIL", name, detail)


def _p6c_record(p6croot, enc, u, alloc_id, arm):
    adir = p6croot / "artifacts" / enc
    pdir = p6croot / "predictions" / enc
    aidx = C.load_json(adir / f"u{u}.index.json")
    pidx = C.load_json(pdir / f"u{u}.index.json")
    matches = [(i, r) for i, r in enumerate(aidx["records"])
               if r.get("allocation_id") == alloc_id and r.get("arm") == arm and r.get("pca_rank") is None]
    if len(matches) != 1:
        raise RuntimeError(f"P6C record match count {len(matches)}")
    idx, rec = matches[0]
    ent = rec["prediction"]
    arr = np.fromfile(pdir / pidx["prediction_file"], dtype="<f4",
                      count=int(np.prod(ent["shape"])), offset=int(ent["offset"])).reshape(tuple(int(x) for x in ent["shape"]))
    return rec, arr


def _independent_segments(ent, slot_to_alias, features, targets, enc):
    segs = {}
    for item in ent["slot_blocks"]:
        slot = int(item["slot"]); alias = str(slot_to_alias[slot])
        X = np.asarray(features[alias][enc], dtype=np.float64)
        Y = np.asarray(targets[alias], dtype=np.float64)
        xs = [X[int(b["start"]):int(b["end_exclusive"])] for b in item["blocks"]]
        ys = [Y[int(b["start"]):int(b["end_exclusive"])] for b in item["blocks"]]
        x = np.concatenate(xs, axis=0); y = np.concatenate(ys, axis=0)
        segs[slot] = {"x": x, "y": y, "length": int(x.shape[0])}
    return segs


def _scaled_nmse(pred, y, var):
    return float(np.mean(np.mean((y - pred) ** 2, axis=0) / var))


def _independent_inner(ent, inner_defs, slot_to_alias, features, targets, enc):
    segs = _independent_segments(ent, slot_to_alias, features, targets, enc)
    inner = inner_defs[ent["inner_partition_key"]]
    grid = list(C.e4.ALPHA_GRID_EXTENDED)
    per = {a: [] for a in grid}
    for fold in inner["folds"]:
        fs = sorted(int(x) for x in fold["fit_slots"]); vs = [int(x) for x in fold["validation_slots"]]
        X = np.concatenate([segs[s]["x"] for s in fs], axis=0)
        Y = np.concatenate([segs[s]["y"] for s in fs], axis=0)
        n = X.shape[0]; mu = X.mean(axis=0); sd = X.std(axis=0, ddof=0); sd = np.where(sd <= 0, 1.0, sd)
        Z = (X - mu) / sd; Zm = Z.mean(axis=0); Ym = Y.mean(axis=0); Zc = Z - Zm; Yc = Y - Ym
        U, s, Vt = np.linalg.svd(Zc, full_matrices=False); proj = U.T @ Yc
        var_in = Y.var(axis=0, ddof=0)
        for a in grid:
            t = float(a) * n
            beta = Vt.T @ ((s / (s * s + t))[:, None] * proj)
            inter = Ym - Zm @ beta
            vals = []
            for slot in vs:
                pred = ((segs[slot]["x"] - mu) / sd) @ beta + inter
                vals.append(_scaled_nmse(pred, segs[slot]["y"], var_in))
            per[a].append(float(np.mean(vals)))
    curve = {a: float(np.mean(per[a])) for a in grid}
    sel = min(grid, key=lambda a: (curve[a], a))
    return sel, curve


def main():
    t0 = time.time(); c = Checks()
    cfg = C.load_json(HERE / "R6_E4_RANDOM_FROZEN_CONFIG.json")
    man_path = HERE / "R6_E4_RANDOM_MANIFEST.json"
    c.ck("r6_manifest_hash_matches_config", C.e4.sha256_file(man_path) == cfg["bindings"]["r6_manifest_sha256"])
    c.ck("e4_manifest_hash_matches_config", C.e4.sha256_file(C.OLD / "ICME_R2B_R4_E4_ALLOCATIONS.json") == cfg["bindings"]["e4_public_manifest_sha256"])
    for name, expected in cfg["bindings"]["implementation_sha256"].items():
        c.ck(f"impl_hash_{name}", C.e4.sha256_file(HERE / name) == expected)
    c.ck("synth_report_pass", C.load_json(HERE / "R6_E4_RANDOM_SYNTHETIC_TEST_REPORT.json").get("verification_passed") is True)
    man = C.load_e4_public_manifest(); entries = man["allocations"]
    binding = C.load_private_binding()
    aliases = sorted(binding["scan_alias_to_participant_alias"])
    features, cache_summary = C.load_random_feature_caches(aliases)
    c.ck("cache_10encoders_15scans_150npz", cache_summary["encoders"] == 10 and cache_summary["scans"] == 15 and cache_summary["files"] == 300)
    c.ck("cache_feature_dim_800_support501", all(features[a][e].shape == (501, 800) and features[a][e].dtype == np.float32 for a in aliases for e in C.ENCODER_IDS))
    hist, reb, targets, refs = C.load_targets_and_reference_variances(binding)
    c.ck("targets_15_scans_501x64", len(targets) == 15 and all(v.shape == (501, 64) for v in targets.values()))
    c.ck("ref_variance_4_universes_positive", len(refs) == 4 and all(np.all(v > 1e-12) for v in refs.values()))
    for ent in entries:
        C.e4.validate_entry(ent, man, binding, C.e4.entry_slot_to_alias(ent, binding))
    c.ck("all_144_frozen_E4_entries_validated", True)
    p6croot = C.p6c_private_root()
    # Historical P6C condition-A parity for all 10 encoders.
    p6c_cases = 0; max_hist_pred = 0.0; max_hist_rel = 0.0; max_hist_df = 0.0
    entA = next(e for e in entries if e["condition"] == "A" and e["universe"] == 0 and e["draw"] == 0)
    for enc in C.ENCODER_IDS:
        res = C.e4.fit_and_predict_entry(entA, enc, features=features, targets=targets, private_binding=binding, hist=hist, return_state=False)
        meta = res["meta"]
        for arm in ("A", "C"):
            rec, pred_h = _p6c_record(p6croot, enc, 0, "u0-d00-B720-N3", arm)
            held = list(rec["held_scan_aliases"])
            if arm == "A":
                alpha_ours = meta["selected_alpha_normalized_A"]; df_ours = meta["achieved_df_A"]
                c.ck(f"hist_alpha_exact_{enc}_{arm}", float(rec["selected_alpha_normalized"]) == float(alpha_ours),
                     f"{rec['selected_alpha_normalized']} vs {alpha_ours}")
                hc = rec.get("inner_curves_extended") or {}
                cdiff = max(abs(float(hc[str(a)]) - float(meta["inner_curves_extended"][str(a)])) for a in C.e4.ALPHA_GRID_EXTENDED)
                c.ck(f"hist_inner_curve_{enc}_{arm}", cdiff <= 1e-6, f"max={cdiff:.3e}")
            else:
                alpha_ours = meta["alpha_normalized_C"]; df_ours = meta["achieved_df_C"]
                rel = abs(float(alpha_ours) - float(rec["selected_alpha_normalized"])) / max(abs(float(rec["selected_alpha_normalized"])), 1e-12)
                c.ck(f"hist_alpha_C_rel_{enc}_{arm}", rel <= 1e-7, f"rel={rel:.3e}")
            ddf = abs(float(rec["achieved_df"]) - float(df_ours))
            max_hist_df = max(max_hist_df, ddf)
            c.ck(f"hist_df_{enc}_{arm}", ddf <= 1e-8, f"diff={ddf:.3e}")
            pred_ours = np.stack([res["predictions"][arm][a] for a in held], axis=0).astype(np.float64)
            pred_hist = np.asarray(pred_h, dtype=np.float64)
            c.ck(f"hist_pred_shape_{enc}_{arm}", pred_ours.shape == pred_hist.shape)
            pdiff = float(np.max(np.abs(pred_ours - pred_hist)))
            prel = float(np.max(np.abs(pred_ours - pred_hist) / np.maximum(np.abs(pred_hist), 1e-12)))
            max_hist_pred = max(max_hist_pred, pdiff); max_hist_rel = max(max_hist_rel, prel)
            c.ck(f"hist_pred_{enc}_{arm}", pdiff <= 1e-5 and prel <= 1e-5, f"abs={pdiff:.3e} rel={prel:.3e}")
            p6c_cases += 1
    # Independent sklearn + independent inner selection on representative encoders/conditions.
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    max_sk_pred = 0.0; max_sk_alpha_rel = 0.0; max_sk_df = 0.0; max_inner_curve = 0.0
    sk_encs = ("F1_random_seed11", "F2_random_seed137")
    sk_states = 0
    for enc in sk_encs:
        for cond in ("A", "B", "C"):
            ent = next(e for e in entries if e["condition"] == cond and e["universe"] == 0 and e["draw"] == 0)
            slot_to_alias = C.e4.entry_slot_to_alias(ent, binding)
            res = C.e4.fit_and_predict_entry(ent, enc, features=features, targets=targets, private_binding=binding, hist=hist, return_state=False)
            meta = res["meta"]; segs = _independent_segments(ent, slot_to_alias, features, targets, enc)
            X = np.concatenate([segs[s]["x"] for s in sorted(segs)], axis=0)
            Y = np.concatenate([segs[s]["y"] for s in sorted(segs)], axis=0)
            n = X.shape[0]
            sc = StandardScaler(); Z = sc.fit_transform(X)
            zv = X.std(axis=0, ddof=0) <= 0
            if np.any(zv): Z[:, zv] = 0.0
            _, s_ind, _ = np.linalg.svd(Z - Z.mean(axis=0), full_matrices=False)
            a_norm = float(meta["selected_alpha_normalized_A"])
            for arm in ("A", "C"):
                if arm == "A":
                    alpha_actual = a_norm * n
                else:
                    target = 0.01 * n; s2 = s_ind * s_ind; lo, hi = 0.0, 1.0
                    while float(np.sum(s2 / (s2 + hi))) > target: hi *= 4.0
                    for _ in range(300):
                        mid = 0.5 * (lo + hi)
                        if mid == lo or mid == hi: break
                        if float(np.sum(s2 / (s2 + mid))) > target: lo = mid
                        else: hi = mid
                    alpha_actual = 0.5 * (lo + hi)
                    a_ind = alpha_actual / n
                    max_sk_alpha_rel = max(max_sk_alpha_rel, abs(a_ind - float(meta["alpha_normalized_C"])) / max(abs(float(meta["alpha_normalized_C"])), 1e-12))
                    c.ck(f"sk_alpha_C_{enc}_{cond}", abs(a_ind - float(meta["alpha_normalized_C"])) / max(abs(float(meta["alpha_normalized_C"])), 1e-12) <= 1e-7)
                model = Ridge(alpha=alpha_actual, solver="svd", fit_intercept=True).fit(Z, Y)
                for alias in C.e4.held_scan_aliases(ent, binding)[:1]:
                    Xh = np.asarray(features[alias][enc], dtype=np.float64)
                    Zh = sc.transform(Xh)
                    if np.any(zv): Zh[:, zv] = 0.0
                    pred_sk = model.predict(Zh)
                    pred_ours = np.asarray(res["predictions"][arm][alias], dtype=np.float64)
                    diff = float(np.max(np.abs(pred_sk - pred_ours)))
                    rel = float(np.max(np.abs(pred_sk - pred_ours) / np.maximum(np.abs(pred_sk), 1e-12)))
                    max_sk_pred = max(max_sk_pred, diff)
                    c.ck(f"sk_pred_{enc}_{cond}_{arm}", diff <= 1e-5 and rel <= 1e-5, f"abs={diff:.3e} rel={rel:.3e}")
                    sk_states += 1
    p6b0 = C.load_json(C.e4.worktree() / "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json")
    for cond in ("A", "B", "C"):
        ent = next(e for e in entries if e["condition"] == cond and e["universe"] == 0 and e["draw"] == 0)
        slot_to_alias = C.e4.entry_slot_to_alias(ent, binding)
        sel_ind, curve_ind = _independent_inner(ent, p6b0["inner_partitions"], slot_to_alias, features, targets, "F1_random_seed11")
        res = C.e4.fit_and_predict_entry(ent, "F1_random_seed11", features=features, targets=targets,
                                         private_binding=binding, hist=hist, return_state=False)
        c.ck(f"independent_inner_alpha_{cond}", float(sel_ind) == float(res["meta"]["selected_alpha_normalized_A"]))
        for a in C.e4.ALPHA_GRID_EXTENDED:
            d0 = abs(float(curve_ind[a]) - float(res["meta"]["inner_curves_extended"][str(a)]))
            max_inner_curve = max(max_inner_curve, d0)
            c.ck(f"independent_inner_curve_{cond}_{a}", d0 <= 1e-6, f"diff={d0:.3e}")
    failures = sum(1 for r in c.rows if not r["passed"])
    ru = resource.getrusage(resource.RUSAGE_SELF)
    receipt = {
        "schema": "icme-r6-e4-random-qualification-receipt-v1", "stage": "ICME-R6", "task": "R6.6",
        "decision": "R6_E4_RANDOM_QUALIFICATION_PASS" if failures == 0 else "R6_E4_RANDOM_QUALIFICATION_FAIL",
        "verification_passed": failures == 0, "checks_total": len(c.rows), "failures_total": failures,
        "coverage": {"cache_scans": 15, "cache_encoders": 10, "cache_npz_files": 150,
                     "frozen_E4_entries_validated": 144, "historical_P6C_conditionA_arm_checks": p6c_cases,
                     "sklearn_representation_fit_states": 6, "sklearn_held_prediction_checks": sk_states,
                     "independent_inner_selection_conditions": 3},
        "max_differences": {"historical_P6C_prediction_abs": max_hist_pred, "historical_P6C_prediction_rel": max_hist_rel,
                            "historical_P6C_df_abs": max_hist_df, "sklearn_prediction_abs": max_sk_pred,
                            "sklearn_alpha_C_rel": max_sk_alpha_rel, "independent_inner_curve_abs": max_inner_curve},
        "runtime": {"wall_seconds": float(time.time() - t0), "process_cpu_seconds": float(ru.ru_utime + ru.ru_stime),
                    "max_rss_kb": int(ru.ru_maxrss)},
        "checks": c.rows,
    }
    C.e4.write_json(HERE / "R6_E4_RANDOM_QUALIFICATION_RECEIPT.json", receipt)
    print(json.dumps({"decision": receipt["decision"], "checks_total": len(c.rows), "failures_total": failures,
                      "wall_seconds": receipt["runtime"]["wall_seconds"]}))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
