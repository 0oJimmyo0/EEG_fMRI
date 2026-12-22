#!/usr/bin/env python3
"""Aggregate PB-N6B private receipts into public-safe aggregate diagnostics."""
from __future__ import annotations
import json, os, sys, time, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn6"
ROTS = [0, 1, 2, 3]; SEEDS = [2027, 2028, 2029]; KS = [5, 10]
EVIDENCE = ["E0", "E1", "E2", "E2_delay", "E3", "E4", "E5"]
SHUF = ["E0", "E1", "E2", "E2_delay", "E3", "E4"]
GROUPS = {0: ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"], 1: ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
          2: ["sbj_3", "sbj_7", "sbj_11", "sbj_15"], 3: ["sbj_4", "sbj_8", "sbj_12", "sbj_16"]}
AGG_METRICS = ["realized_gain", "oracle_gain", "regret", "mse", "sign_accuracy",
               "utility_weighted_sign_accuracy", "pooled_within_pair_r2", "mean_pair_within_r2",
               "tie_D_fraction", "tie_pred_fraction"]


def mean_defined(vals):
    ok = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    return (float(np.mean(ok)) if ok else None), int(len(ok)), int(len(vals))


def bootstrap_paired(deltas):
    d = np.asarray(deltas, dtype=np.float64); n = d.size
    if n == 0:
        return {"mean": None, "median": None, "positive_count": 0, "n": 0, "ci_low": None, "ci_high": None}
    rng = np.random.Generator(np.random.PCG64(62027))
    idx = rng.integers(0, n, size=(10000, n))
    draws = d[idx].mean(axis=1)
    ci = np.percentile(draws, [2.5, 97.5], method="linear")
    return {"mean": float(d.mean()), "median": float(np.median(d)), "positive_count": int(np.sum(d > 0)),
            "negative_count": int(np.sum(d < 0)), "zero_count": int(np.sum(d == 0)), "n": int(n),
            "ci_low": float(ci[0]), "ci_high": float(ci[1]), "bootstrap_draws": 10000,
            "bootstrap_rng": "PCG64 seed 62027 fresh per comparison"}


def main():
    receipts = {}
    file_hashes = {}
    for r in ROTS:
        for s in SEEDS:
            fp = os.path.join(PRIV, "receipts", f"B_rotation{r}_seed{s}.json")
            receipts[(r, s)] = json.load(open(fp))
            file_hashes[os.path.basename(fp)] = hashlib.sha256(open(fp, "rb").read()).hexdigest()
    out = {
        "schema": "cmj-pbn6b-public-results-v1",
        "stage": "PB-N6B — Information availability diagnostics",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seeds": SEEDS, "budgets_K": KS, "rotations": ROTS,
        "evaluation_groups_frozen": {str(k): v for k, v in GROUPS.items()},
        "evidence_classes": EVIDENCE, "shuffled_evidence_classes": SHUF,
        "shuffle_key_template": "[6201, int(seed), int(rotation), int(K), int(participant_num)] -> numpy.random.default_rng(SeedSequence(key)).permutation(B_participant); whole-block loss vector rows permuted within participant; exact per-participant keys in private receipts",
        "ridge": {"alpha": 1.0, "fit_intercept": True, "standardization": "fit-only per-column mean/pop std, constant std scaled by 1, training centered; E3/E4 cached Gram dual ridge"},
        "privacy": "Public aggregate only; no participant IDs/private rows/labels/predictions/weights; private receipts and prediction npz under authorized pbn6 private root.",
        "private_receipt_sha256": file_hashes,
        "budgets": {},
    }
    for K in KS:
        pairs = None
        # per participant aggregated over seeds: key (r,p,ev,mode) -> dict metric
        pseed = {}
        pair_metrics_all = {}
        dims = None
        for r in ROTS:
            for s in SEEDS:
                d = receipts[(r, s)]["budgets"][str(K)]
                pairs = [tuple(x) for x in d["pairs"]]
                dims = d["feature_dims_with_pair_cols"]
                for ev in EVIDENCE:
                    modes = ["true"] + (["shuffled"] if ev in SHUF else [])
                    for mode in modes:
                        for p in d["evaluation_participants"]:
                            pa = d["participant_aggregates"][ev][mode][p]
                            pair_metrics_all.setdefault((r, s, p, ev, mode), d["metrics_per_pair_private"][ev][mode][p])
                            for scope in ("a_positive_primary", "a_zero_control"):
                                key = (r, p, ev, mode, scope)
                                pseed.setdefault(key, {}).setdefault(s, pa[scope])
        # participant means across seeds
        pmean = {}
        for key, bys in pseed.items():
            if len(bys) != len(SEEDS):
                raise RuntimeError(f"missing seed entries for {key}: {sorted(bys)}")
            agg = {}
            for mt in AGG_METRICS:
                m, nd, nt = mean_defined([bys[s].get(mt) for s in SEEDS])
                agg[mt] = m
                if mt in ("utility_weighted_sign_accuracy", "pooled_within_pair_r2", "mean_pair_within_r2"):
                    agg[mt + "_defined_seeds"] = nd
                    agg[mt + "_total_seeds"] = nt
            for cnt in ("tie_D_count", "tie_pred_count", "n_blocks_total"):
                agg[cnt] = int(sum(int(bys[s].get(cnt, 0)) for s in SEEDS))
            agg["n_pairs"] = int(bys[SEEDS[0]].get("n_pairs", 0))
            agg["defined"] = bool(all(bys[s].get("defined", False) for s in SEEDS))
            pmean[key] = agg
        # summaries rotation and overall17
        evidence_summary = {}
        for ev in EVIDENCE:
            modes = ["true"] + (["shuffled"] if ev in SHUF else [])
            evidence_summary[ev] = {}
            for mode in modes:
                scope_doc = {}
                for scope in ("a_positive_primary", "a_zero_control"):
                    rot_sum = {}
                    for r in ROTS:
                        evp = sorted(GROUPS[r], key=lambda x: int(x.split("_")[1]))
                        vals = {}
                        for mt in AGG_METRICS:
                            ms = [pmean[(r, p, ev, mode, scope)].get(mt) for p in evp]
                            if mt in ("tie_D_fraction", "tie_pred_fraction"):
                                ok = [x for x in ms if x is not None]
                                vals[mt] = float(np.mean(ok)) if ok else None
                            else:
                                vals[mt], nd, nt = mean_defined(ms)
                                if mt in ("utility_weighted_sign_accuracy", "pooled_within_pair_r2", "mean_pair_within_r2"):
                                    vals[mt + "_defined_participants"] = nd; vals[mt + "_total_participants"] = nt
                        vals["n_blocks_total"] = int(sum(pmean[(r, p, ev, mode, scope)]["n_blocks_total"] for p in evp))
                        vals["tie_D_count"] = int(sum(pmean[(r, p, ev, mode, scope)]["tie_D_count"] for p in evp))
                        vals["tie_pred_count"] = int(sum(pmean[(r, p, ev, mode, scope)]["tie_pred_count"] for p in evp))
                        rot_sum[f"rotation{r}"] = vals
                    allkeys = [(r, p) for r in ROTS for p in sorted(GROUPS[r], key=lambda x: int(x.split("_")[1]))]
                    overall = {}
                    for mt in AGG_METRICS:
                        ms = [pmean[(r, p, ev, mode, scope)].get(mt) for (r, p) in allkeys]
                        if mt in ("tie_D_fraction", "tie_pred_fraction"):
                            ok = [x for x in ms if x is not None]
                            overall[mt] = float(np.mean(ok)) if ok else None
                        else:
                            overall[mt], nd, nt = mean_defined(ms)
                            if mt in ("utility_weighted_sign_accuracy", "pooled_within_pair_r2", "mean_pair_within_r2"):
                                overall[mt + "_defined_participants"] = nd; overall[mt + "_total_participants"] = nt
                    overall["n_blocks_total"] = int(sum(pmean[(r, p, ev, mode, scope)]["n_blocks_total"] for (r, p) in allkeys))
                    overall["tie_D_count"] = int(sum(pmean[(r, p, ev, mode, scope)]["tie_D_count"] for (r, p) in allkeys))
                    overall["tie_pred_count"] = int(sum(pmean[(r, p, ev, mode, scope)]["tie_pred_count"] for (r, p) in allkeys))
                    rot_sum["overall17"] = overall
                    scope_doc[scope] = rot_sum
                evidence_summary[ev][mode] = scope_doc
        # paired comparisons (participant means across seeds) focusing E2-E1 etc, a>0 primary
        comparisons = []
        def add_comp(name, ev_a, mode_a, ev_b, mode_b, mt, scope="a_positive_primary", rotations=True):
            allkeys = [(r, p) for r in ROTS for p in sorted(GROUPS[r], key=lambda x: int(x.split("_")[1]))]
            # overall17
            dvals = []
            for (r, p) in allkeys:
                va = pmean[(r, p, ev_a, mode_a, scope)].get(mt)
                vb = pmean[(r, p, ev_b, mode_b, scope)].get(mt)
                if va is not None and vb is not None:
                    dvals.append(float(va) - float(vb))
            comparisons.append({"comparison": name, "metric": mt, "scope": scope, "evidence_a": ev_a, "mode_a": mode_a,
                                "evidence_b": ev_b, "mode_b": mode_b, "level": "overall17", **bootstrap_paired(dvals),
                                "raw_participant_deltas_anonymous_sorted": sorted([float(x) for x in dvals])})
            if rotations:
                for r in ROTS:
                    evp = sorted(GROUPS[r], key=lambda x: int(x.split("_")[1]))
                    ds = []
                    for p in evp:
                        va = pmean[(r, p, ev_a, mode_a, scope)].get(mt)
                        vb = pmean[(r, p, ev_b, mode_b, scope)].get(mt)
                        if va is not None and vb is not None:
                            ds.append(float(va) - float(vb))
                    comparisons.append({"comparison": name, "rotation": r, "metric": mt, "scope": scope,
                                        "evidence_a": ev_a, "mode_a": mode_a, "evidence_b": ev_b, "mode_b": mode_b,
                                        "level": "rotation", **bootstrap_paired(ds),
                                        "raw_participant_deltas_anonymous_sorted": sorted([float(x) for x in ds])})
        for mt in ("realized_gain", "regret", "mse", "sign_accuracy", "utility_weighted_sign_accuracy", "pooled_within_pair_r2"):
            add_comp("E2_true_minus_E1_true", "E2", "true", "E1", "true", mt)
            add_comp("E2_true_minus_E2_delay_true", "E2", "true", "E2_delay", "true", mt)
            add_comp("E2_true_minus_E2_shuffled", "E2", "true", "E2", "shuffled", mt)
            add_comp("E2_shuffled_minus_E1_shuffled", "E2", "shuffled", "E1", "shuffled", mt)
            add_comp("E2_delay_true_minus_E1_true", "E2_delay", "true", "E1", "true", mt)
        # a=0 control primary comparison E2-E1 as well
        for mt in ("realized_gain", "regret", "mse", "sign_accuracy"):
            add_comp("a0_E2_true_minus_E1_true", "E2", "true", "E1", "true", mt, scope="a_zero_control", rotations=False)
        # strata by a, b, gap from per-pair metrics averaged over seeds within participant
        strata = {}
        for ev in EVIDENCE:
            modes = ["true"] + (["shuffled"] if ev in SHUF else [])
            strata[ev] = {}
            for mode in modes:
                # average across seeds per participant/pair first
                p_seed_pair = {}
                for r in ROTS:
                    for p in sorted(GROUPS[r], key=lambda x: int(x.split("_")[1])):
                        pair_keys = [f"{a}_{b}" for a, b in pairs]
                        p_seed_pair[(r, p)] = {}
                        for pk in pair_keys:
                            ms = [pair_metrics_all[(r, s, p, ev, mode)][pk] for s in SEEDS]
                            p_seed_pair[(r, p)][pk] = {mt: mean_defined([m.get(mt) for m in ms])[0] for mt in
                                                       ("realized_gain", "regret", "mse", "sign_accuracy", "utility_weighted_sign_accuracy")}
                            p_seed_pair[(r, p)][pk]["tie_D_count"] = int(sum(m["tie_D_count"] for m in ms))
                            p_seed_pair[(r, p)][pk]["tie_pred_count"] = int(sum(m["tie_pred_count"] for m in ms))
                            p_seed_pair[(r, p)][pk]["n_blocks"] = int(sum(m["n_blocks"] for m in ms))
                strat_ev = {"by_a": {}, "by_b": {}, "by_gap": {}}
                for kind, fn in (("by_a", lambda a, b: a), ("by_b", lambda a, b: b), ("by_gap", lambda a, b: b - a)):
                    vals_by = {}
                    for a, b in pairs:
                        vals_by.setdefault(str(fn(a, b)), []).append((a, b))
                    for sval, plist in vals_by.items():
                        per_p = []
                        for r in ROTS:
                            for p in sorted(GROUPS[r], key=lambda x: int(x.split("_")[1])):
                                pm = p_seed_pair[(r, p)]
                                acc = {}
                                for mt in ("realized_gain", "regret", "mse", "sign_accuracy", "utility_weighted_sign_accuracy"):
                                    mm = [pm[f"{a}_{b}"][mt] for a, b in plist if pm[f"{a}_{b}"][mt] is not None]
                                    acc[mt] = float(np.mean(mm)) if mm else None
                                acc["tie_D_count"] = int(sum(pm[f"{a}_{b}"]["tie_D_count"] for a, b in plist))
                                acc["tie_pred_count"] = int(sum(pm[f"{a}_{b}"]["tie_pred_count"] for a, b in plist))
                                acc["n_blocks"] = int(sum(pm[f"{a}_{b}"]["n_blocks"] for a, b in plist))
                                per_p.append(acc)
                        agg = {}
                        for mt in ("realized_gain", "regret", "mse", "sign_accuracy", "utility_weighted_sign_accuracy"):
                            m_val, nd, nt = mean_defined([x[mt] for x in per_p])
                            agg[mt] = m_val
                            if mt == "utility_weighted_sign_accuracy":
                                agg["utility_weighted_defined_participants"] = nd; agg["utility_weighted_total_participants"] = nt
                        agg["tie_D_fraction"] = float(sum(x["tie_D_count"] for x in per_p) / max(1, sum(x["n_blocks"] for x in per_p)))
                        agg["tie_pred_fraction"] = float(sum(x["tie_pred_count"] for x in per_p) / max(1, sum(x["n_blocks"] for x in per_p)))
                        agg["tie_D_count"] = int(sum(x["tie_D_count"] for x in per_p))
                        agg["tie_pred_count"] = int(sum(x["tie_pred_count"] for x in per_p))
                        agg["n_blocks"] = int(sum(x["n_blocks"] for x in per_p))
                        strat_ev[kind][sval] = agg
                strata[ev][mode] = strat_ev
        out["budgets"][str(K)] = {
            "pairs": [list(x) for x in pairs], "feature_dims_with_pair_cols": dims,
            "evidence_summary": evidence_summary, "paired_comparisons": comparisons, "strata": strata,
            "notes": {
                "primary_information_comparison": "a_positive_primary: uniform average over pairs with a>0 within participant, seeds averaged within participant, participant means; E2 vs E1 realized CE gain difference reported.",
                "a_zero_control": "a_zero_control reported separately as information-null control.",
                "ties_undefined": "tie counts/fractions and defined/undefined participant counts reported; undefined denominators produce null entries and defined counts.",
            },
        }
    out["status"] = "COMPLETE"
    outp = os.path.join(HERE, "CMJ_PBN6B_RESULTS.json")
    with open(outp, "w") as f:
        json.dump(out, f, indent=2); f.write("\n")
    print("N6B_AGG", os.path.getsize(outp), "bytes", len(out["budgets"]["10"]["paired_comparisons"]), "comparisons")


if __name__ == "__main__":
    main()
