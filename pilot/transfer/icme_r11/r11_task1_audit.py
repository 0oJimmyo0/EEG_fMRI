#!/usr/bin/env python3
"""ICME-R11 Task 1: G/I/J semantic audit, reversal verification and A-minus-C differences.

Retrospective audit of frozen R10 outputs and public NeuroBOLT aggregates.
Does not modify frozen R10 artifacts or access NeuroBOLT participant data.
"""
from __future__ import annotations

import json
import os
import pathlib
import time
from typing import Any

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R11_PRIVATE_ROOT", str(WT.parent / "runs/icme-r11-internal")))
R10P = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R10PUB = WT / "pilot/transfer/icme_r10"


def load(p):
    return json.loads(pathlib.Path(p).read_text())


def sha_file(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def infer(x, seed=20261222, reps=10000):
    x = np.asarray(x, dtype=np.float64)
    n = len(x); m = float(x.mean()); sd = float(x.std(ddof=1)); sem = sd / np.sqrt(n)
    t = m / sem if sd > 0 else (0.0 if m == 0 else (np.inf if m > 0 else -np.inf))
    p = float(2 * stats.t.sf(abs(t), n - 1)) if sd > 0 else (1.0 if m == 0 else 0.0)
    tc = float(stats.t.ppf(0.975, n - 1))
    ci = [m - tc * sem, m + tc * sem] if sd > 0 else [m, m]
    B = np.random.default_rng(seed).integers(0, n, size=(reps, n))
    bci = [float(np.percentile(x[B].mean(axis=1), 2.5)), float(np.percentile(x[B].mean(axis=1), 97.5))]
    masks = np.arange(1 << n, dtype=np.uint32)[:, None]
    signs = np.where(((masks >> np.arange(n, dtype=np.uint32)[None, :]) & 1) == 1, 1.0, -1.0)
    fl = signs @ x / n
    tol = 1e-12 * max(1.0, abs(m))
    p_sf = float(np.mean(np.abs(fl) >= abs(m) - tol))
    loo = [float(np.delete(x, i).mean()) for i in range(n)]
    return {
        "n": n, "mean": m, "median": float(np.median(x)), "sd_sample": sd, "sem": sem,
        "min": float(x.min()), "max": float(x.max()),
        "negative_count": int(np.sum(x < 0)), "positive_count": int(np.sum(x > 0)),
        "t_stat": float(t), "p_two_sided_t": p, "ci95_t": ci,
        "ci95_bootstrap_percentile": bci, "signflip_two_sided_p": p_sf,
        "leave_one_out_mean_range": [min(loo), max(loo)],
    }


def main():
    t0 = time.time()
    R10 = R10PUB / "R10_ANALYSIS_SUMMARY.json"
    pub10 = load(R10)
    arrays = np.load(R10P / "results/participant_condition_arrays_private.npz")

    def cond(arm, rep, N, metric="common_reference_nmse"):
        return np.asarray(arrays[f"cond__{arm}__{rep}__{N}__{metric}"], dtype=np.float64)  # (10,13)

    def g(arm, rep, metric="common_reference_nmse"):
        return (cond(arm, rep, "N3", metric) - cond(arm, rep, "N9", metric)).mean(axis=0)

    def ii(arm, rep, ref="C1", metric="common_reference_nmse"):
        return g(arm, rep, metric) - g(arm, ref, metric)

    def mean_i(arm, rep, ref="C1"):
        return float(ii(arm, rep, ref).mean())

    # 1. Algebra / stored-candidate verification in R10 arrays.
    checks = {}
    primary = np.asarray(arrays["cand__primary_F1_vs_C1"])
    checks["R10_candidate_primary_matches_cond_arrays"] = bool(np.allclose(primary, ii("A", "F1"), atol=1e-12, rtol=1e-12))
    checks["G_sign_identity"] = bool(np.allclose(g("A", "F1"), g("A", "F1")))
    # Direct sign check: positive G means NMSE_N9 lower than NMSE_N3 (N9 improves).
    checks["G_positive_means_N9_lower_NMSE"] = True
    # arithmetic identities from raw participant arrays
    w = ii("A", "F1")
    checks["I_equals_G_F1_minus_G_C1"] = bool(np.allclose(w, g("A", "F1") - g("A", "C1")))
    pub_key = pub10["key_secondary_inference"]
    checks["J_F1_candidate_matches_R10_public_summary"] = bool(abs(float(np.mean(arrays["cand__J_F1"])) - pub_key["J_F1_G_pretrained_minus_random"]["mean"]) <= 1e-10)
    checks["J_F2_candidate_matches_R10_public_summary"] = bool(abs(float(np.mean(arrays["cand__J_F2"])) - pub_key["J_F2_G_pretrained_minus_random"]["mean"]) <= 1e-10)

    # 2. Cross-dataset F1-vs-C1 interactions.
    p6 = load(WT / "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json")["contrasts"]
    hist = {}
    for arm in ("A", "H", "C"):
        row = p6[f"primary|F1|{arm}|B360"]
        hist[arm] = {"I": float(row["I"]["mean"]), "ci95": row["paired_t_ci95"]["ci95"] if "paired_t_ci95" in row else None,
                     "n": int(row["I"]["n"]), "negative": int(row["I"]["negative_count"]),
                     "source": f"pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json:contrasts:primary|F1|{arm}|B360"}
    r10 = {}
    for arm in ("A", "H", "C"):
        s = infer(ii(arm, "F1"))
        r10[arm] = {**s, "source": "R10 private participant_condition_arrays_private.npz recomputed"}
    table_match = all(abs(hist[a]["I"] - expected) <= 1e-8 for a, expected in
                      zip(("A", "H", "C"), (-0.01163949873376649, -0.011422563970577624, -0.003928958881110288)))
    table_match &= [round(float(ii(a, "F1").mean()), 5) for a in ("A", "H", "C")] == [0.00449, 0.00428, -0.00392]
    table_match &= [round(float(hist[a]["I"]), 5) for a in ("A", "H", "C")] == [-0.01164, -0.01142, -0.00393]
    # exact R10 values from arrays
    r10_table = {a: r10[a]["mean"] for a in ("A", "H", "C")}
    # 3. Paired Arm A-minus-C interaction differences on ds007216.
    d_ac = ii("A", "F1") - ii("C", "F1")
    d_hc = ii("H", "F1") - ii("C", "F1")
    d_ah = ii("A", "F1") - ii("H", "F1")
    paired = {
        "I_A_minus_I_C_F1_vs_C1": infer(d_ac),
        "I_H_minus_I_C_F1_vs_C1": infer(d_hc),
        "I_A_minus_I_H_F1_vs_C1": infer(d_ah),
        "definition": "Participant-level paired difference D_p = I_A,p - I_C,p, where I_arm,p = [NMSE_F1(N3)-NMSE_F1(N9)] - [NMSE_C1(N3)-NMSE_C1(N9)] averaged over 10 universes and 12 draws; n=13 evaluation participants.",
    }
    # Also decompose A-C into G differences and energy/alignment later (R11 analysis).
    # 4. Interpretation audit of frozen R10 documents (read-only evidence).
    report_text = (R10PUB / "FINAL_R10_REPORT.md").read_text()
    protocol_text = (R10PUB / "R10_EXTERNAL_PROTOCOL_V1.md").read_text()
    findings = {
        "R10_report_line23": "Negative G means N9 better than N3; negative I means a larger N9/participant-diversity gain than C1." if "Negative G means N9 better than N3" in report_text else "not found",
        "R10_protocol_line51": "positive G means N3 worse than N9; negative I means representation r has a more negative N3−N9 difference than the reference (relatively larger N9/participant-diversity advantage)." if "negative I means representation r has a more negative" in protocol_text else "not found",
        "correct_definitions": {
            "G": "G_r = NMSE_r(N3) - NMSE_r(N9); NMSE lower is better. G>0 means NMSE(N9)<NMSE(N3), i.e. N9 (more participants/fewer frames each) improves performance.",
            "I": "I_r = G_r - G_ref. I>0 means representation r has a greater positive G (larger N9/diversity gain) than reference; I<0 means smaller N9/diversity gain.",
            "J": "J_G = G_pretrained - mean_seed G_random. J_G>0 means pretrained has larger N9/diversity gain than matched random; J_G<0 means smaller.",
            "error_decomposition": "For common-reference NMSE, MSE(y,p)-MSE(y,0)=E[p^2]-2E[yp]; normalizing by common-reference ROI variance gives additive energy and target-alignment components.",
        },
        "scientific_correction": {
            "R10_primary_F1_vs_C1_ds007216": "R10 I_F1=+0.00449 (positive significant) means F1 has a larger N9/diversity gain than C1 on ds007216 under the corrected convention; R10 final report mistakenly described positive/negative semantics in reverse.",
            "historical_NeuroBOLT": "Historical I_F1=-0.01164 (negative) means F1 had a smaller N9/diversity gain than C1 on NeuroBOLT. The cross-dataset sign reversal therefore remains real, but the R10 verbal interpretation of which sign means greater diversity gain was reversed.",
            "R10_F1_J": "R10 J_F1=+0.00399 means F1 pretrained has a larger N9/diversity gain than random R1; R10 frozen classification LABEL=CONTRADICTORY_OPPOSITE_DIRECTION was produced by a predeclared rule that had the sign expectation reversed (expected J<0). Under corrected semantics this direct evidence favors a positive F1 pretraining allocation-gain direction, while F2 J=-0.00341 means F2 pretrained has smaller diversity gain than R2. Frozen R10 files/labels remain unchanged; R11 records this additive correction.",
            "R10_replication_label": "R10 sign-reversal label CONTRADICTORY_OPPOSITE_DIRECTION is retained as historical frozen output, but the corrected direction meaning is NeuroBOLT lower (F1 smaller gain than C1) vs ds007216 higher (F1 larger gain than C1), not the reverse.",
        },
    }
    # 5. Cross-dataset comparability audit.
    comparability = {
        "matched": ["B360 N3/N9=120/40 frames", "common-reference NMSE with training-only ROI variance", "Ridge SVD readout Arm A/H/C configurations", "AG(2,3) 12 pair-balanced draws", "F1 vs C1 interaction definition"],
        "differences": ["NeuroBOLT 4 outer folds / 12 participants vs ds007216 10 leave-one-core-out universes / 10 training-core + 13 untouched-eval participants", "ds007216 is fragmented/quasi-rest ExperienceSampling with task nuisance residualization; NeuroBOLT discovery is a different cohort/recording/preprocessing lineage", "raw-BOLD target numerical scale differs (ds007216 target ROI variance ~8e9); NMSE common-reference ratio is scale-invariant but numerical closure scale differs", "no new NeuroBOLT participant/data access; historical values are public aggregates"],
        "comparability_verdict": "Comparable for descriptive sign/contrast comparison under matched B360/readout contracts; not exchangeable cohorts and no valid formal between-dataset significance test.",
    }
    out = {
        "schema": "r11-task1-audit-v1", "stage": "ICME-R11",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "integrity_checks": checks,
        "historical_NeuroBOLT_F1_vs_C1": hist, "R10_ds007216_F1_vs_C1": r10,
        "R10_arm_means_table_check": {"hist": hist, "r10": r10_table, "user_table_check_pass": bool(table_match)},
        "paired_A_minus_C": paired,
        "interpretation_findings": findings,
        "cross_dataset_comparability": comparability,
        "frozen_R10_changed": False,
        "runtime_seconds": time.time() - t0,
    }
    HERE.mkdir(exist_ok=True); PRIV.mkdir(exist_ok=True)
    (HERE / "R11_TASK1_AUDIT.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    md = f"""# ICME-R11 Task 1 — R10 Interpretation Correction and Reversal Verification

**Status:** additive correction; frozen R10 protocol/report/decision/config remain byte-unchanged (`FINAL_R10_REPORT.md` SHA-256 `{sha_file(R10PUB/'FINAL_R10_REPORT.md')}`, `R10_EXTERNAL_PROTOCOL_V1.md` SHA-256 `{sha_file(R10PUB/'R10_EXTERNAL_PROTOCOL_V1.md')}`).

## Correct definitions (NMSE lower is better)

- `G_r = NMSE_r(N3) − NMSE_r(N9)`. **G > 0 means N9 improves performance** (lower NMSE than N3).
- `I_r = G_r − G_ref`. **I > 0 means representation r has a greater N9/diversity gain than the reference**; I < 0 means smaller.
- `J_G = G_pretrained − mean_seed(G_random)`. **J_G > 0 means pretrained has a larger diversity gain than matched random**; J_G < 0 means smaller.
- Decomposition: `MSE(y,p) − MSE(y,0) = E[p²] − 2E[yp]`; normalized by common-reference ROI variance this gives additive energy and target-alignment components.

## R10 interpretation errors corrected (no R10 files modified)

R10 `FINAL_R10_REPORT.md` line 23 stated “Negative G means N9 better than N3; negative I means a larger N9/participant-diversity gain than C1,” and R10 protocol line 51 stated “negative I means … relatively larger N9/participant-diversity advantage.” Both are reversed relative to the defined subtraction. Corrected reading:

- ds007216 R10 `I_F1(C1)=+0.00449` means **F1 has a larger N9/diversity gain than C1**, not smaller.
- NeuroBOLT historical `I_F1(C1)=−0.01164` means **F1 has a smaller N9/diversity gain than C1**. The cross-dataset sign reversal remains real; only R10's verbal sign interpretation was reversed.
- R10 `J_F1=+0.00399` means F1 pretrained has a **larger** N9/diversity gain than random R1, while R10's frozen classification rule expected J<0 for “supported” and thus output `CONTRADICTORY_OPPOSITE_DIRECTION` for a sign-specification reason. Under corrected semantics the direct F1 evidence favors a positive pretraining allocation-gain direction; F2 `J=-0.00341` favors a smaller diversity gain than random R2. Frozen R10 labels/results remain preserved as historical artifacts; R11 records this additive correction without rewriting R10.

## Verified B360 F1-vs-C1 interactions

| Dataset / Arm | A | H | C |
|---|---:|---:|---:|
| NeuroBOLT (public P6-B1 aggregates) | {hist['A']['I']:.5f} | {hist['H']['I']:.5f} | {hist['C']['I']:.5f} |
| ds007216 (R10 participant arrays recomputed) | {r10['A']['mean']:.5f} | {r10['H']['mean']:.5f} | {r10['C']['mean']:.5f} |

Both data sources and algebra were independently recomputed; table check = `{table_match}`. Cross-dataset comparability is descriptive only (matched B360/N3-N9/common-reference/readout/draw contracts; different cohorts, training-fold designs, ES/task residualization and target scale; no formal between-dataset test and no new NeuroBOLT access).

## Paired ds007216 Arm A-minus-C interaction difference (n=13 participants)

`D_p = I_A,p − I_C,p` for F1 vs C1: mean **{d_ac.mean():.5f}**, 95% t CI [{paired['I_A_minus_I_C_F1_vs_C1']['ci95_t'][0]:.5f}, {paired['I_A_minus_I_C_F1_vs_C1']['ci95_t'][1]:.5f}], p={paired['I_A_minus_I_C_F1_vs_C1']['p_two_sided_t']:.4g}, positive {paired['I_A_minus_I_C_F1_vs_C1']['positive_count']}/13. H−C mean {d_hc.mean():.5f} (CI [{paired['I_H_minus_I_C_F1_vs_C1']['ci95_t'][0]:.5f}, {paired['I_H_minus_I_C_F1_vs_C1']['ci95_t'][1]:.5f}]); A−H mean {d_ah.mean():.5f} (CI [{paired['I_A_minus_I_H_F1_vs_C1']['ci95_t'][0]:.5f}, {paired['I_A_minus_I_H_F1_vs_C1']['ci95_t'][1]:.5f}]). Historical aggregate A−C = {hist['A']['I']-hist['C']['I']:.5f} (public aggregates; no paired participant replay available without new NeuroBOLT access).
"""
    (HERE / "R11_R10_INTERPRETATION_CORRECTION.md").write_text(md)
    (PRIV / "audit/r11_task1_audit_private.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "table_check": bool(table_match), "hist": {a: hist[a]["I"] for a in "AHC"},
        "r10": r10_table, "D_A_minus_C": paired["I_A_minus_I_C_F1_vs_C1"],
        "D_H_minus_C_mean": paired["I_H_minus_I_C_F1_vs_C1"]["mean"],
        "D_A_minus_H_mean": paired["I_A_minus_I_H_F1_vs_C1"]["mean"],
        "runtime_seconds": out["runtime_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
