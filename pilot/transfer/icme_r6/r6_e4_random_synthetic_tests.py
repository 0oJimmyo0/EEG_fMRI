"""ICME-R6 R6.6 synthetic regression tests (no real data access)."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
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


def _syn_binding():
    universes = {}
    for u in range(4):
        universes[str(u)] = {
            "fit_participants": [f"p{u}_{s}" for s in range(9)],
            "held_participants": [f"h{u}_{j}" for j in range(3)],
            "fit_scans": [f"syn_fit_{u}_{s}" for s in range(9)],
            "held_scans": [f"syn_held_{u}_{j}" for j in range(3)],
            "slots": [{"slot": s, "fit_scan_alias": f"syn_fit_{u}_{s}"} for s in range(9)],
        }
    return {"schema": "icme-r2b-r4-e4-private-role-binding-v1",
            "scan_alias_to_participant_alias": {}, "participant_aliases_sorted": [f"participant_{i:03d}" for i in range(12)],
            "universes": universes}


def main():
    t0 = time.time(); c = Checks()
    e4 = C.e4
    man = C.load_e4_public_manifest()
    entries = man["allocations"]
    c.ck("e4_manifest_144_entries", len(entries) == 144)
    c.ck("encoders_10_2arch_5seeds", len(C.ENCODER_IDS) == 10 and len(set(C.ENCODER_IDS)) == 10 and
         all(sum(1 for e in C.ENCODER_IDS if e.startswith(a)) == 5 for a in C.ARCHS))
    c.ck("expected_fit_states_1440", len(entries) * len(C.ENCODER_IDS) == 1440)
    c.ck("all_entries_exact_720", all(int(e["total_frames"]) == 720 for e in entries))
    c.ck("A_B_same_slots", all(
        next(e for e in entries if e["condition"] == "A" and e["universe"] == u and e["draw"] == d)["sorted_slots"] ==
        next(e for e in entries if e["condition"] == "B" and e["universe"] == u and e["draw"] == d)["sorted_slots"]
        for u in range(4) for d in range(12)))
    if (HERE / "R6_E4_RANDOM_MANIFEST.json").is_file():
        rm = C.load_json(HERE / "R6_E4_RANDOM_MANIFEST.json")
        c.ck("r6_manifest_1440_states", len(rm.get("states", [])) == 1440)
        c.ck("r6_manifest_encoder_coverage", sorted({x["encoder_id"] for x in rm["states"]}) == sorted(C.ENCODER_IDS))
    # Synthetic fits for one encoder on A/B/C entries, using frozen e4 fitting helper.
    binding = _syn_binding()
    feats, targets = {}, {}
    rng = np.random.default_rng(7)
    aliases = sorted({a for u in binding["universes"].values() for a in u["fit_scans"] + u["held_scans"]})
    for alias in aliases:
        X = rng.normal(size=(501, 12)).astype(np.float64)
        Y = X @ rng.normal(size=(12, 64)) + 0.3 * rng.normal(size=(501, 64))
        feats[alias] = {"F1_random_seed11": X}
        targets[alias] = Y
    sel = [next(e for e in entries if e["condition"] == cond and e["universe"] == 0 and e["draw"] == 0) for cond in ("A", "B", "C")]
    results = {}
    for ent in sel:
        res = e4.fit_and_predict_entry(ent, "F1_random_seed11", features=feats, targets=targets,
                                       private_binding=binding, hist=None, return_state=True)
        results[ent["condition"]] = res
        meta = res["meta"]
        c.ck(f"fit_{ent['condition']}_rows720", meta["n_fit_rows"] == 720)
        c.ck(f"fit_{ent['condition']}_armA_alpha_grid", any(abs(meta["selected_alpha_normalized_A"] - a) < 1e-15 for a in e4.ALPHA_GRID_EXTENDED))
        c.ck(f"fit_{ent['condition']}_armC_df_rel", abs(meta["achieved_df_C"] - 7.2) / 7.2 <= 1e-6)
        c.ck(f"fit_{ent['condition']}_curves13", len(meta["inner_curves_extended"]) == 13)
        c.ck(f"fit_{ent['condition']}_pred_shape", all(p.shape == (501, 64) for p in res["predictions"]["A"].values()))
    # Leakage: perturb held target must not change fitted params/predictions.
    held0 = binding["universes"]["0"]["held_scans"][0]
    tpert = {k: v.copy() for k, v in targets.items()}
    tpert[held0] += 1000.0
    res2 = e4.fit_and_predict_entry(sel[0], "F1_random_seed11", features=feats, targets=tpert,
                                    private_binding=binding, hist=None, return_state=False)
    c.ck("held_target_perturbation_no_fit_change",
         bool(np.array_equal(results["A"]["parameters"]["A"]["coef"], res2["parameters"]["A"]["coef"]) and
              np.array_equal(results["A"]["predictions"]["A"][held0], res2["predictions"]["A"][held0])))
    # sklearn Ridge equivalence on synthetic data.
    hist = e4.import_historical_modules(); fit = hist["fusing"] if "fusing" in hist else hist["fitting"]
    X = rng.normal(size=(60, 8)); X[:, 3] = 2.5; Y = rng.normal(size=(60, 3))
    state = fit.prepare_design_state(X, Y, pca_rank=None)
    params = fit.ridge_params(state, 3.0 * 60)
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    Z = StandardScaler().fit_transform(X); Z[:, 3] = 0.0
    model = Ridge(alpha=3.0 * 60, solver="svd", fit_intercept=True).fit(Z, Y)
    c.ck("sklearn_ridge_parity", bool(np.allclose(fit.predict_params(state, params, X), model.predict(Z), atol=1e-8, rtol=1e-8)))
    # Config / manifest binding if frozen files exist.
    if (HERE / "R6_E4_RANDOM_FROZEN_CONFIG.json").is_file() and (HERE / "R6_E4_RANDOM_MANIFEST.json").is_file():
        cfg = C.load_json(HERE / "R6_E4_RANDOM_FROZEN_CONFIG.json")
        c.ck("frozen_manifest_hash_matches_config", e4.sha256_file(HERE / "R6_E4_RANDOM_MANIFEST.json") == cfg["bindings"]["r6_manifest_sha256"])
    failures = sum(1 for r in c.rows if not r["passed"])
    report = {"schema": "icme-r6-e4-random-synthetic-test-report-v1", "checks_total": len(c.rows),
              "failures_total": failures, "verification_passed": failures == 0,
              "checks": c.rows, "runtime": {"wall_seconds": float(time.time() - t0)}}
    C.e4.write_json(HERE / "R6_E4_RANDOM_SYNTHETIC_TEST_REPORT.json", report)
    print(json.dumps({"checks_total": len(c.rows), "failures_total": failures, "passed": failures == 0}))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
