"""ICME-R5 Task 2: independent audit of central primary Arm A interaction robustness.

Independently reconstructs participant-level I effects from existing P6-B1
scoring arrays (12 participants), checks against public contrast values,
verifies LOO sign reversals for all 15 primary Arm A interactions across
B360/B720/B1440, separates them from the broader 79/480 sensitive E3 effects,
and audits sign conventions, effective sample size, shared cores, uncertainty
aggregation, seeds and multiplicity. No new fitting or confirmatory inference.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
OLD = WT / "pilot/transfer/icme_internal"
SEED = 20261222
N_RESAMPLES = 10000

FIELDS = [
    "record_type", "contrast_id", "representation", "reference", "arm", "budget", "n_participants",
    "effect_mean", "negative_count", "positive_count", "sd_sample", "min", "max",
    "loo_mean_min", "loo_mean_max", "loo_mean_range", "loo_sign_reversal_count",
    "loo_influential_rank_ascending", "loo_influential_value", "loo_influential_loo_mean",
    "bootstrap_seed", "bootstrap_resamples", "bootstrap_ci_low", "bootstrap_ci_high",
    "per_draw_range", "per_draw_sd", "fold_means", "fold_range",
    "signflip_status", "signflip_one_sided_p", "signflip_two_sided_p", "holm_stepdown_value",
    "reconstructed_sorted_max_abs_diff_vs_public", "source_artifacts", "notes",
]


def sign(x: float) -> int:
    if abs(x) <= 1e-15:
        return 0
    return 1 if x > 0 else -1


def bootstrap_ci(v, seed=SEED, n=10000):
    vals = np.asarray(v, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(n, vals.size))
    means = vals[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> int:
    p6 = json.loads((WT / "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json").read_text())
    contrasts = p6["contrasts"]
    p6root = Path(os.environ["P6B1_PRIVATE_ROOT"]).resolve()
    sr = json.loads((p6root / "full/results/scoring_results_private.json").read_text())
    sa = np.load(p6root / "full/results/scoring_arrays_private.npz")
    idx_by_key = {}
    for i, g in enumerate(sr["group_keys"]):
        k = f"{g['group']}|{g['variant']}|{g['arm']}|{g['pca_rank'] if g['pca_rank'] is not None else 'None'}|B{g['budget']}|N{g['n_participants']}"
        idx_by_key[k] = i
    # Verify scoring array order and participant dimension.
    checks = []
    def ck(name, cond, detail=""):
        checks.append({"name": name, "passed": bool(cond), "detail": str(detail)})
        if not cond:
            print("FAIL", name, detail)

    def participant_condition_nmse(variant, arm, budget, n):
        key = f"primary|{variant}|{arm}|None|B{budget}|N{n}"
        arr = sa["common_reference_nmse"][idx_by_key[key]]
        return arr.mean(axis=0)  # mean over draws -> 12 participant values

    # Reconstruct participant-level I for 15 primary Arm A contexts.
    fams = [("C2", "C2_ordered"), ("F1", "F1_ordered"), ("F2", "F2_ordered"), ("M1", "M1_ordered"), ("M2", "M2_native")]
    budgets = [360, 720, 1440]
    rows = []
    sig_rows = {r["contrast_id"]: r for r in p6["assumption_conditional_sign_flip_holm_diagnostics_not_gates"]["rows"]}
    max_recon_diff = 0.0
    all_rows_sensitive = []
    for fam, variant in fams:
        for b in budgets:
            cid = f"primary|{fam}|A|B{b}"
            rec = contrasts[cid]
            pub_vals = np.asarray(rec["I"]["sorted_anonymized_values"], dtype=np.float64)
            pub_mean = float(rec["I"]["mean"])
            # independent reconstruction from scoring arrays
            n3 = participant_condition_nmse(variant, "A", b, 3)
            n9 = participant_condition_nmse(variant, "A", b, 9)
            c1n3 = participant_condition_nmse("C1_ordered", "A", b, 3)
            c1n9 = participant_condition_nmse("C1_ordered", "A", b, 9)
            ivals = (n3 - n9) - (c1n3 - c1n9)
            recon_sorted = np.sort(ivals)
            diff = float(np.max(np.abs(recon_sorted - pub_vals)))
            max_recon_diff = max(max_recon_diff, diff)
            ck(f"reconstruct_sorted_I_values_{cid}", diff <= 1e-10, f"diff={diff:.3e}")
            ck(f"reconstruct_mean_{cid}", abs(float(ivals.mean()) - pub_mean) <= 1e-10)
            # LOO on reconstructed participant values (also equivalent multiset to public values)
            loo = np.array([(ivals.sum() - ivals[i]) / (len(ivals) - 1) for i in range(len(ivals))])
            loo_rev = int(sum(1 for x in loo if sign(x) != sign(pub_mean) and sign(x) != 0))
            ck(f"loo_zero_sign_reversal_{cid}", loo_rev == 0, f"reversals={loo_rev}")
            # Also compute from public sorted values to verify invariant
            loo_pub = np.array([(pub_vals.sum() - pub_vals[i]) / (len(pub_vals) - 1) for i in range(len(pub_vals))])
            loo_rev_pub = int(sum(1 for x in loo_pub if sign(x) != sign(pub_mean) and sign(x) != 0))
            ck(f"loo_zero_sign_reversal_public_{cid}", loo_rev_pub == 0)
            shifts = np.abs(loo - float(ivals.mean()))
            infl = int(np.argmax(shifts))
            rank_asc = int(np.where(np.sort(ivals) == ivals[infl])[0][-1] + 1)
            lo, hi = bootstrap_ci(ivals)
            draws = rec.get("I_per_draw_values", [])
            folds = rec.get("I_fold_means_outer_u0_to_u3", [])
            sf = sig_rows.get(f"I_{fam}({b})")
            if sf is not None:
                sf_status = "existing frozen exploratory exact sign-flip/Holm diagnostic (assumption-conditional; not a gate/confirmatory)"
                sf1, sf2, holm = sf["one_sided_signflip_p_arithmetic"], sf["two_sided_signflip_p_arithmetic"], sf["holm_stepdown_value_arithmetic"]
            else:
                sf_status = "B360 supporting budget not in frozen 10-primary sign-flip/Holm diagnostic; no new confirmatory inference"
                sf1 = sf2 = holm = None
            rows.append({
                "record_type": "primary_A_interaction", "contrast_id": cid, "representation": fam,
                "reference": "C1", "arm": "A", "budget": b, "n_participants": 12,
                "effect_mean": float(ivals.mean()), "negative_count": int(np.sum(ivals < 0)),
                "positive_count": int(np.sum(ivals > 0)), "sd_sample": float(ivals.std(ddof=1)),
                "min": float(ivals.min()), "max": float(ivals.max()),
                "loo_mean_min": float(loo.min()), "loo_mean_max": float(loo.max()),
                "loo_mean_range": float(loo.max() - loo.min()), "loo_sign_reversal_count": loo_rev,
                "loo_influential_rank_ascending": rank_asc, "loo_influential_value": float(ivals[infl]),
                "loo_influential_loo_mean": float(loo[infl]),
                "bootstrap_seed": SEED, "bootstrap_resamples": N_RESAMPLES,
                "bootstrap_ci_low": lo, "bootstrap_ci_high": hi,
                "per_draw_range": (max(draws) - min(draws)) if draws else None,
                "per_draw_sd": float(np.std(draws, ddof=1)) if len(draws) > 1 else None,
                "fold_means": json.dumps([float(x) for x in folds]) if folds else None,
                "fold_range": (max(folds) - min(folds)) if folds else None,
                "signflip_status": sf_status, "signflip_one_sided_p": sf1, "signflip_two_sided_p": sf2,
                "holm_stepdown_value": holm, "reconstructed_sorted_max_abs_diff_vs_public": diff,
                "source_artifacts": "P6B1_SCIENTIFIC_RESULTS.json contrasts + private scoring_arrays_private.npz (existing discovery verification input)",
                "notes": "G=NMSE(N3)-NMSE(N9); I=G_target-G_C1; negative I=smaller diversity benefit vs C1; participants are independent unit; draws/folds/seeds are not independent participants",
            })
            if loo_rev > 0:
                all_rows_sensitive.append(cid)
    ck("all_15_primary_A_interactions_zero_LOO_reversal", len(all_rows_sensitive) == 0, str(all_rows_sensitive))
    # Broader 79/480 sensitive effects from icme_internal E3.
    e3 = list(csv.DictReader((OLD / "PARTICIPANT_ROBUSTNESS.csv").open()))
    sensitive = [r for r in e3 if int(r["loo_sign_reversal_count"] or 0) > 0]
    sensitive_primary_A = [r for r in sensitive if r["source_stage"] == "P6-B1" and r["effect_type"] == "I"
                           and r["contrast_id"].startswith("primary|") and "|A|" in r["contrast_id"]]
    ck("broader_sensitive_count_79_of_480", len(sensitive) == 79 and len(e3) == 480, f"{len(sensitive)}/{len(e3)}")
    ck("sensitive_set_contains_zero_primary_A_interactions", len(sensitive_primary_A) == 0, f"n={len(sensitive_primary_A)}")
    # Summary row
    rows.append({
        "record_type": "summary", "contrast_id": "ALL_15_PRIMARY_ARM_A_INTERACTIONS",
        "representation": "C2,F1,F2,M1,M2", "reference": "C1", "arm": "A", "budget": "360,720,1440",
        "n_participants": 12, "effect_mean": None,
        "negative_count": sum(r["negative_count"] for r in rows if r["record_type"] == "primary_A_interaction"),
        "positive_count": sum(r["positive_count"] for r in rows if r["record_type"] == "primary_A_interaction"),
        "sd_sample": None, "min": None, "max": None,
        "loo_mean_min": min(r["loo_mean_min"] for r in rows if r["record_type"] == "primary_A_interaction"),
        "loo_mean_max": max(r["loo_mean_max"] for r in rows if r["record_type"] == "primary_A_interaction"),
        "loo_mean_range": max(r["loo_mean_range"] for r in rows if r["record_type"] == "primary_A_interaction"),
        "loo_sign_reversal_count": sum(r["loo_sign_reversal_count"] for r in rows if r["record_type"] == "primary_A_interaction"),
        "loo_influential_rank_ascending": None, "loo_influential_value": None, "loo_influential_loo_mean": None,
        "bootstrap_seed": SEED, "bootstrap_resamples": N_RESAMPLES, "bootstrap_ci_low": None, "bootstrap_ci_high": None,
        "per_draw_range": None, "per_draw_sd": None, "fold_means": None, "fold_range": None,
        "signflip_status": "15-row audit includes 10 B1440/B720 in frozen primary diagnostics and 5 B360 supporting-budget rows; no confirmatory inference",
        "signflip_one_sided_p": None, "signflip_two_sided_p": None, "holm_stepdown_value": None,
        "reconstructed_sorted_max_abs_diff_vs_public": max_recon_diff,
        "source_artifacts": "15 primary Arm A rows + icme_internal PARTICIPANT_ROBUSTNESS.csv broader sensitivity summary",
        "notes": f"All 15 primary Arm A interactions have zero LOO sign reversals; broader E3 sensitivity set has {len(sensitive)}/{len(e3)} rows with LOO sign reversal; overlap={len(sensitive_primary_A)}",
    })
    with (HERE / "PRIMARY_INTERACTION_ROBUSTNESS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in FIELDS})
    # Audit notes.
    audit = {
        "sign_convention": "G_r(b)=NMSE_r(N3)-NMSE_r(N9); I_r(b)=G_r(b)-G_C1(b); negative I means smaller diversity benefit relative to C1, not necessarily worse absolute prediction. Original P5/P2/P3/P4-B0 26ch screen formulas are sign-consistent (target-Minus-reference benefit interaction).",
        "effective_sample_size": "Independent evaluation unit is the 12 discovery participants (15 scans; scans averaged within participant). Draws (12), folds (4) and random seeds (5, P6-C only) are repeated design/initialization factors, not independent participants. E3 participant bootstrap resamples participant clusters (n=12; P5 n=5 public only).",
        "shared_training_cores": "Four outer-fit universes are overlapping 9-participant subsets of the same 12 participants; every participant is outer-held once. Fits share training participants/cores, so participant-cluster CIs describe conditional variability around this fixed cohort, not population generalization.",
        "uncertainty_aggregation": "Per-scan/ROI metrics are averaged over scans within participant, then over 12 draws, then equally across 12 participants (participant-macro, ROI-macro). Public P6-B1 contrast bootstrap used seed 20261222 on private participant order; reconstructed scoring-array bootstrap with same seed/10,000 resamples on aligned participant order is used for audit CIs; small order-dependent CI differences are expected. All intervals are descriptive.",
        "seed_handling": "P6-C five random initializations [11,23,47,89,137] are averaged within participant before J=G_pretrained-mean_seed(G_random); seeds are not participants; no n=60 inflation or seed selection. E4 deterministic Ridge/allocations have no random initialization; bootstrap seed 20261223 used only for E4 descriptive intervals.",
        "multiplicity": "Frozen P6-B1 exploratory sign-flip/Holm family is the 10 primary Arm A contrasts at B1440/B720 (4096 exact sign assignments; Holm stepdown on one-sided arithmetic p; alpha=0.05 diagnostic ordering only; not a progression gate or confirmatory FWER inference). B360 supporting-budget interactions are outside that 10-contrast family and audited descriptively only. Amended A1 exploratory labels used fixed rules, not p-value gates.",
        "primary_A_zero_LOO_reversal": len(all_rows_sensitive) == 0,
        "broader_E3_sensitive_effects": {"sensitive_rows": len(sensitive), "total_rows": len(e3),
                                         "overlap_with_15_primary_A": len(sensitive_primary_A),
                                         "note": "Broader 79/480 sensitive effects arise from all P2-P6 contrast/effect families including non-primary/control/bridge/global/PCA/G-target/random J; they do not contradict the zero-reversal result for the 15 primary Arm A interactions."},
        "reconstruction_max_abs_diff_vs_public": max_recon_diff,
        "checks_total": len(checks), "failures_total": sum(1 for c in checks if not c["passed"]),
        "checks": checks,
    }
    (HERE / "task2_findings.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"checks_total": len(checks), "failures_total": audit["failures_total"],
                      "max_recon_diff": max_recon_diff, "sensitive": len(sensitive)}))
    return 0 if audit["failures_total"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
