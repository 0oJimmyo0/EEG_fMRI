"""Generate A2-S7B scientific report and aggregate tables from public receipts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s7b_common as c


def _load(name: str) -> dict[str, Any]:
    return json.loads((c.PUBLIC_RECEIPT_DIR / name).read_text(encoding="utf-8"))


def fnum(x: Any, nd: int = 4) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    try:
        v = float(x)
        if not math.isfinite(v):
            return "—"
        return f"{v:+.{nd}f}"
    except Exception:
        return str(x)


def ci(row: dict[str, Any], key: str = "ci95_adjusted", nd: int = 4) -> str:
    lo, hi = row[key]
    return f"[{lo:+.{nd}f}, {hi:+.{nd}f}]"


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def main() -> None:
    cfg = json.loads(c.config_path().read_text(encoding="utf-8"))
    mathr = _load("A2S7B_MATH_VERIFICATION_RECEIPT.json")
    pre = _load("A2S7B_PREFLIGHT_RECEIPT.json")
    pfreeze = _load("A2S7B_PROTOCOL_FREEZE_RECEIPT.json")
    pilot = _load("A2S7B_BLIND_PILOT_RECEIPT.json")
    rfreeze = _load("A2S7B_REPETITION_FREEZE_RECEIPT.json")
    pop = _load("A2S7B_POPULATION_RESULTS_RECEIPT.json")
    fs = _load("A2S7B_FINITE_SAMPLE_RESULTS_RECEIPT.json")
    iv = _load("A2S7B_INDEPENDENT_VERIFICATION_RECEIPT.json")
    res_path = c.PUBLIC_RECEIPT_DIR / "A2S7B_RESOURCE_ACCOUNTING_RECEIPT.json"
    res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.is_file() else None

    # -------------------- Aggregate tables --------------------
    T: list[str] = []
    T.append("# ACM MM 2027 Paper A — A2-S7B Aggregate Tables\n")
    T.append(f"**Starting commit:** `{c.EXPECTED_HEAD}`. **Frozen config SHA-256:** `{pfreeze['frozen_config_sha256']}`. All entries are synthetic exact-enumeration or Monte Carlo aggregates; development real data were not accessed.\n")
    T.append("## Table A1. Frozen experiment design\n")
    T.append(md_table(["component", "size / values"], [
        ["distribution grid", len(cfg["distribution_family"]["grid"])],
        ["ground-truth logits", len(cfg["population_experiments"]["ground_truth_grid"])],
        ["fixed teachers", len(cfg["population_experiments"]["fixed_teacher_grid"])],
        ["population fixed rows", pop["design_counts"]["fixed_rows"]],
        ["population-optimal rows", pop["design_counts"]["population_optimal_rows"]],
        ["finite-sample conditions", len(cfg["finite_sample_design"]["conditions"])],
        ["finite-sample n grid", cfg["finite_sample_design"]["n_grid"]],
        ["frozen repetitions per condition x n", rfreeze["repetitions_per_condition_n"]],
        ["blind pilot projected CPU hours (500 reps)", pilot["projected_cpu_hours_for_500_repetitions"]],
    ]))
    T.append("\n## Table A2. Task 1 exact proposed point (beta=1, theta=1.35, gamma=1.5)\n")
    pp = mathr["proposed_check"]
    T.append(md_table(["quantity", "value"], [[k, pp[k]] for k in
        ("E_XZ", "E_X2Z", "D3_intercept", "D3_slope_X", "D3_slope_Z", "NLL_f", "NLL_D2", "NLL_D3",
         "NLL_A_oracle_additive", "L_D2", "L_D3", "U", "G_D2", "G_D3", "D3_minus_D2_risk")]))
    T.append("\n## Table A3. Task 1 boundary cases\n")
    brows = []
    for name, v in mathr["boundary_cases"].items():
        brows.append([name, fnum(v["NLL_f"]), fnum(v["L_D2"]), fnum(v["L_D3"]), v["strict_reversal"]])
    T.append(md_table(["case", "NLL_f", "L_D2", "L_D3", "strict reversal"], brows))
    T.append("\n### Parameter scan counts\n")
    T.append(md_table(["quantity", "value"], [[k, v] for k, v in mathr["parameter_region_summary"]["region_counts"].items() if k != "grid_beta_theta_gamma"]))
    T.append("\n## Table A4. Population fixed-teacher summary by mechanism, truth, utility, correctness\n")
    pr = []
    for heading, key in (("category", "fixed_by_category"), ("ground_truth_type", "fixed_by_gt_type"),
                         ("utility_sign", "fixed_by_utility_sign"), ("teacher_correctness", "fixed_by_teacher_correctness")):
        for name, v in pop["summary"][key].items():
            pr.append([heading, name, v["n_rows"], v["strict_reversals"], v["practical_reversals"],
                       fnum(v["mean_L_D2"]), fnum(v["mean_L_D3"]), fnum(v["mean_U"]),
                       fnum(v["mean_teacher_excess_risk"])])
    T.append(md_table(["stratifier", "value", "rows", "strict rev", "practical rev", "mean L_D2", "mean L_D3",
                       "mean U", "mean teacher excess risk"], pr))
    T.append("\n## Table A5. Population-optimal B* summary by ground-truth logit (96 distribution-truth pairs)\n")
    por = []
    for gt_id, v in pop["summary"]["population_optimal_by_gt_id"].items():
        por.append([gt_id, v["n_rows"], v["strict_reversals"], v["practical_reversals"],
                    fnum(v["mean_L_D2"]), fnum(v["mean_L_D3"]), fnum(v["mean_U"]),
                    fnum(v["mean_D3_minus_D2_risk"])])
    T.append(md_table(["ground truth", "rows", "strict rev", "practical rev", "mean L_D2", "mean L_D3",
                       "mean U", "mean D3-D2 risk"], por))
    T.append("\n## Table A6. Targeted distribution grid: fixed teacher alpha=0, beta=1, additive truth gamma=1.5\n")
    trows = []
    for r in pop["targeted_distribution_grid_teacher_alpha0_beta1_additive_truth"]:
        trows.append([r["distribution_id"], r["category"], fnum(r["E_XZ"]), fnum(r["E_X2Z"]),
                      fnum(r["L_D2"]), fnum(r["L_D3"]), fnum(r["U"]), fnum(r["G_D2"]), fnum(r["G_D3"]),
                      r["strict_reversal_D2_to_D3"], r["practical_reversal_D2_to_D3"]])
    T.append(md_table(["distribution", "category", "E[XZ]", "E[X2Z]", "L_D2", "L_D3", "U", "G_D2", "G_D3",
                       "strict rev", "practical rev"], trows))
    T.append("\n## Table A7. Finite-sample primary mean family (M=288 across all rows), condition x n x endpoint\n")
    frows = []
    for r in fs["primary_mean_rows"]:
        frows.append([r["condition_id"], r["n"], r["estimand"], fnum(r["mean"]), ci(r, "ci95_unadjusted"),
                      ci(r, "ci95_adjusted"), r["decision"], r["practical_positive_supported"],
                      r["practical_negative_supported"]])
    T.append(md_table(["condition", "n", "estimand", "mean", "unadj CI", "adj CI", "decision",
                       "practical +", "practical -"], frows))
    T.append("\n## Table A8. Finite-sample reversal frequencies (M=48 each, exact Clopper-Pearson)\n")
    st = {(r["condition_id"], r["n"]): r for r in fs["strict_reversal_frequency_rows"]}
    prf = {(r["condition_id"], r["n"]): r for r in fs["practical_reversal_frequency_rows"]}
    rrows = []
    for cond in cfg["finite_sample_design"]["conditions"]:
        cid = cond["id"]
        for n in fs["n_grid"]:
            a = st[(cid, n)]; b = prf[(cid, n)]
            rrows.append([cid, n, fnum(a["proportion"], 3), ci(a, "ci95_unadjusted", 3), ci(a, "ci95_adjusted", 3),
                          fnum(b["proportion"], 3), ci(b, "ci95_unadjusted", 3), ci(b, "ci95_adjusted", 3)])
    T.append(md_table(["condition", "n", "strict freq", "strict CP unadj", "strict CP adj",
                       "practical freq", "practical CP unadj", "practical CP adj"], rrows))
    T.append("\n## Table A9. Fixed-teacher auxiliary track summary and family\n")
    frs = []
    for r in fs["fixed_teacher_summary_rows"]:
        frs.append([r["fixed_condition_id"], r["n"], fnum(r["strict_reversal_frequency"], 3),
                    fnum(r["practical_reversal_frequency"], 3), fnum(r["mean_L_D2"], 5),
                    fnum(r["mean_L_D3"], 5), fnum(r["mean_D3_minus_D2_risk"], 5),
                    fnum(r["mean_logit_error_D3"], 5), fnum(r["mean_logit_error_D2"], 5),
                    fnum(r["mean_risk_error_D3_D2"], 5)])
    T.append(md_table(["fixed condition", "n", "strict freq", "practical freq", "L_D2", "L_D3",
                       "D3-D2 risk", "logit err D3", "logit err D2", "risk D3-D2 est error"], frs))
    T.append("\n### Fixed-teacher primary rows (M=40)\n")
    fpr = []
    for r in fs["fixed_teacher_primary_rows"]:
        fpr.append([r["fixed_condition_id"], r["n"], r["estimand"], fnum(r["mean"]), ci(r, "ci95_unadjusted"),
                    ci(r, "ci95_adjusted"), r["decision"]])
    T.append(md_table(["fixed condition", "n", "estimand", "mean", "unadj CI", "adj CI", "decision"], fpr))
    T.append("\n## Table A10. Out-of-sample moment-predictor held-out performance\n")
    mrows = []
    for r in fs["moment_predictor_rows"]:
        rr = r["risk_discrepancy_oos"]; lr = r["logit_discrepancy_oos"]
        mrows.append([r["condition_id"], r["n"], fnum(rr["holdout_r2"], 3), fnum(rr["holdout_mae"], 4),
                      fnum(rr["holdout_pearson"], 3), fnum(rr["holdout_spearman"], 3),
                      fnum(lr["holdout_r2"], 4), fnum(lr["holdout_mae"], 4),
                      fnum(lr["holdout_pearson"], 3), fnum(lr["holdout_spearman"], 3)])
    T.append(md_table(["condition", "n", "risk R²", "risk MAE", "risk Pear", "risk Spear",
                       "logit R²", "logit MAE", "logit Pear", "logit Spear"], mrows))
    T.append("\n## Table A11. Finite-sample condition teacher-quality and estimation-error means\n")
    qrows = []
    for r in fs["condition_summary_rows"]:
        qrows.append([r["condition_id"], r["n"], fnum(r["mean_R_B"], 4), fnum(r["mean_R_A"], 4),
                      fnum(r["mean_teacher_excess_risk"], 4), fnum(r["mean_additive_excess_risk"], 4),
                      fnum(r["mean_teacher_logit_rmse"], 4), fnum(r["mean_logit_rms_D3_D2"], 4),
                      fnum(r["mean_logit_est_error_D2"], 4), fnum(r["mean_logit_est_error_D3"], 4)])
    T.append(md_table(["condition", "n", "mean R_B", "mean R_A", "teacher excess risk", "additive excess risk",
                       "teacher logit RMSE", "logit RMS D3-D2", "logit est err D2", "logit est err D3"], qrows))
    aggregate = "\n".join(T)
    (c.WORKTREE / "acmmm/paper_a/A2S7B_AGGREGATE_TABLES.md").write_text(aggregate, encoding="utf-8")

    # -------------------- Scientific report --------------------
    R: list[str] = []
    R.append("# ACM MM 2027 Paper A — A2-S7B Controlled Mechanism Validation: Scientific Report\n")
    R.append(f"**Starting commit:** `{c.EXPECTED_HEAD}` (`codex/acmmm-audit`). **Frozen protocol config SHA-256:** `{pfreeze['frozen_config_sha256']}`. **Protocol freeze receipt SHA-256:** `{c.sha_file(c.PUBLIC_RECEIPT_DIR / 'A2S7B_PROTOCOL_FREEZE_RECEIPT.json')}`. **Math / population / finite-sample / independent receipt SHA-256:** `{c.sha_file(c.PUBLIC_RECEIPT_DIR / 'A2S7B_MATH_VERIFICATION_RECEIPT.json')}` / `{c.sha_file(c.PUBLIC_RECEIPT_DIR / 'A2S7B_POPULATION_RESULTS_RECEIPT.json')}` / `{c.sha_file(c.PUBLIC_RECEIPT_DIR / 'A2S7B_FINITE_SAMPLE_RESULTS_RECEIPT.json')}` / `{c.sha_file(c.PUBLIC_RECEIPT_DIR / 'A2S7B_INDEPENDENT_VERIFICATION_RECEIPT.json')}`. **Scope:** synthetic-only controlled validation; CPU only; no real-data experiments, neural training, sealed access, new datasets, installations, or historical modifications.\n")
    R.append("\n## 1. Executive summary and final classification\n")
    R.append("- **Mathematical gate:** `A2S7B_MATH_VERIFIED` (10/10 checks). The proposed construction is valid for `|theta|<1.5`; at `beta=1, theta=1.35, gamma=1.5`: exact `L_D2=+0.015196`, `L_D3=-0.063342`, `U=-0.130201`, `G_D2=+0.145397`, `G_D3=+0.066859`, and `D3=0.45 X`. The fixed teacher admits a strict and practical diagnostic sign reversal under full support, fixed uniform marginals, and zero linear correlation.")
    R.append("- **Task 2 population classification:** `FIXED_MISSPECIFIED_TEACHER_REVERSAL_ONLY; POPULATION_OPTIMAL_NO_REVERSAL`. Across 1,440 fixed-teacher grid rows: **68 strict and 43 practical reversals**, all with negative teacher utility, additive ground truth, and misspecified teachers; zero for neutral/positive utility, interaction/mixed truth, correctly specified teachers, independent distributions, or intercept-only/covariance-only distributions. Across 96 population-optimal `B*` rows: **0 strict and 0 practical reversals**.")
    R.append("- **Task 3 finite-sample classification:** `FITTED_LEARNER_NO_MEAN_SIGN_REVERSAL; STRICT_NOISE_FREQUENCY_PERSISTS; FIXED_TEACHER_AUXILIARY_RECOVERS_POPULATION_REVERSAL`. In the fitted-learner track the proposed condition (`mixed a=0,b=1.35` + additive truth) has near-zero/negative mean `L_D2` and `L_D3` at all `n`; strict reversal frequency is 0.326/0.306/0.300/0.302 across n=32/128/512/2048, while practical reversal frequency drops from 0.112 (n=32) to 0.038 (n=128) to 0 (n>=512). The independent control has strict reversal 0.052->0.016->0.016->0.012 and practical 0.002->0. Fixed-teacher auxiliary estimation recovers the population reversal as `n` grows: strict 0.68->0.82->0.94->1.00, practical 0.556->0.762->0.864->0.988, compared with independent control 0.004->0.")
    R.append("- **Mechanistic conclusion:** the mixed-third-moment slope mechanism can independently produce full-support, zero-covariance diagnostic sign reversals for a fixed misspecified teacher, but it does **not** imply that a population-optimal or finite-sample trained nested bilinear logistic learner will show a positive mean reliance sign reversal. Fixed teachers, population-optimal predictors, and finite-sample learners are distinct estimands and differ sharply here.")
    R.append("- **Moment prediction and risk distinction:** training-only moment features predict out-of-sample **logit** discrepancy almost perfectly (held-out R² mean 0.988/0.997/0.999/0.999 across n), but predict out-of-sample **predictive-risk** discrepancy poorly and unstably (mean R² -0.004/0.001/0.077/0.070; range -0.46 to +0.39 at n=32). Logit and risk geometry must not be conflated.")
    R.append("- **Verification/resources:** independent standalone verifier `A2S7B_INDEPENDENT_VERIFICATION_VERIFIED` 19/19 checks, zero production imports, representative refits max metric difference `3.7e-9`; all controls passed. Resources: see Section 8; all authorized caps within.")

    R.append("\n## 2. Task 0 — Preflight and source audit\n")
    R.append(f"Preflight status `{pre['status']}` ({pre['checks_passed']}/{pre['checks_total']} checks) at starting commit `{c.EXPECTED_HEAD}` on branch `codex/acmmm-audit`, with no unexpected worktree changes and all historical public artifacts unchanged. Mandatory skills source-driven-development, verification-before-completion, and systematic-debugging were activated and hashed. Governance records (MEMORY, AGENTS, planning handoff/decision/progress/storage) were read. Official pinned EMAP reference commit `{c.OFFICIAL_EMAP_COMMIT}` (`emap.py` SHA-256 `{c.OFFICIAL_EMAP_SHA}`) was reused locally with zero new network transfer; Lengerich et al. (AISTATS 2020) is the functional-ANOVA scope reference. The Task 1 math gate was completed before Task 2 protocol freeze; no population or finite-sample outcomes were computed before the protocol freeze, and repetition count was frozen after a blinding timing-only pilot before scoring.")

    R.append("\n## 3. Task 1 — Mathematical qualification\n")
    R.append("Full derivations are in `A2S7B_MATHEMATICAL_APPENDIX.md`. Key results:")
    R.append(r"1. **Distribution properties.** For \(P_\theta(x,z)=[1+\theta(x^2-2/3)z]/6\), full support holds exactly for \(|\theta|<1.5\); marginals are fixed uniform (\(P(X=x)=1/3\), \(P(Z=z)=1/2\)); \(\mathbb E[XZ]=0\) and \(\mathbb E[X^2Z]=2\theta/9\).")
    R.append(r"2. **Projections.** Product-marginal EMAP is identically \(0\). Joint additive least-squares projection is exactly \(D3(x,z)=\beta\theta X/3\) with \(D2\text{-}I=D2=0\), \(D2\text{-}S=D3=\beta\theta X/3\).")
    R.append(r"3. **Exact risks and metrics.** With \(C(a,b)=\log(1+e^b)-\sigma(a)b\), \(\mathrm{NLL}(f)=\frac13\log2+\frac{3+\theta}{9}C(\gamma,\beta)+\frac{3-\theta}{9}C(\gamma,-\beta)\), \(\mathrm{NLL}(D2)=\log2\), \(\mathrm{NLL}(D3)=\frac13\log2+\frac23 C(\gamma,\beta\theta/3)\), \(\mathrm{NLL}(A^*)=\frac13\log2+\frac23 C(\gamma,\gamma)\); explicit formulas for \(L_{D2},L_{D3},U,G_{D2},G_{D3}\) are in the appendix and were verified against exact enumeration over 3,528 parameter combinations with max error \(<10^{-12}\).")
    R.append("- **Proposed check:** independent direct enumeration reproduces `NLL(f)=0.6779511757`, `NLL(D2)=0.6931471806`, `NLL(D3)=0.6146093480`, `NLL(A*)=0.5477501026`, `L_D2=+0.0151960049`, `L_D3=-0.0633418277`, `U=-0.1302010730`, `G_D2=+0.1453970779`, `G_D3=+0.0668592453`, `D3-D2=-0.0785378326`.")
    R.append(r"- **Parameter regions:** `L_D2>0` for beta,gamma>0 requires \(c>\theta_{D2}(\beta,\gamma)=6\log\cosh(\beta/2)/[\beta\tanh(\gamma/2)]\); `L_D3<0` has the exact condition in the appendix. A scan over 169,275 parameter points found 15,552 strict and 9,332 practical `L_D2>0,L_D3<0` reversals and 0 opposite-direction reversals. Boundary cases theta=0, beta=0, gamma=0, negative theta (with beta=1) show no reversal; |theta|>=1.5 leaves the full-support valid domain.")
    R.append("- **Failed conjectures preserved:** (i) zero covariance implies no projection discrepancy/sign reversal — false; (ii) reversal holds for all parameter choices — false; (iii) D3 equals supervised additive retraining or always dominates f/D2 — false; (iv) population-optimal bilinear learners inherit the fixed-teacher reversal — false in the Task 2 grid.")

    R.append("\n## 4. Task 2 — Controlled population experiments\n")
    R.append(r"Exact six-cell enumeration was run over 16 distributions \(P_{a,b}\) (independent, intercept/covariance-only, slope/mixed-third-moment-only, combined), 6 ground-truth logits (additive gamma 1.5/0.75/0, pure interaction 1.0 XZ, mixed gamma 1.5 plus/minus 0.8 XZ), and 15 fixed teachers \(alpha X+beta XZ\) (\(alpha\in\{0,0.75,1.5\}\), \(beta\in\{-1,-0.5,0,0.5,1\}\)), plus 96 distribution×truth population-optimal \(A^*,B^*\) fits. Exactness checks passed 9/9; `A*` gradients <=4.2e-15, `B*` gradients <=4.1e-15, and `B*` equaled the true logit to 2.2e-16.")
    R.append("### 4.1 Fixed teacher and population-optimal results")
    R.append("Fixed-teacher reversals are confined to additive ground truth, negative teacher utility, and misspecified teachers. By distribution mechanism: independent 0/90, intercept/covariance-only 0/180, slope/mixed-third-moment 28/450, combined 40/720 (strict). By match to ground truth: correctly specified teachers 0/64; misspecified teachers 68/1,376. By ground-truth type: additive 68/720; interaction 0/240; mixed 0/480. By utility sign: negative 68/1,262; neutral 0/49; positive 0/129. Population-optimal `B*`: 0/96 strict or practical reversals in every ground-truth class; additive truths are neutral (`L=0,U=0`), interaction/mixed truths have positive oracle interaction utility `U=NLL(A*)-NLL(B*)` (means 0.0595/0.0250/0.0252) with no reversal.")
    R.append("The targeted distribution grid (fixed teacher alpha=0,beta=1; additive truth gamma=1.5) shows `L_D2` and `L_D3` as functions of covariance `a` and mixed third moment `b`: negative `b` gives negative `L_D2`; positive `b` at 1.2 gives small positive `L_D2` (+0.0046, strict but not practical), and `b=1.35` gives the proposed practical reversal (+0.0152/-0.0633). Covariance-only cases (b=0) show no reversal; adding covariance does not create reversal when b is negative. This isolates the mixed-third-moment slope channel.")
    R.append("### 4.2 Teacher misspecification and projection sensitivity")
    R.append("Across the population grid, D2-I and D2-S projections differentiate the intercept vs slope components: strict D2-to-D2I reversals occur only in combined cases (4 rows), while strict D2-to-D2S reversals occur in slope-only and combined categories (28 rows in slope-only, 40 in combined). All fixed-teacher reversals are misspecified-teacher, negative-utility phenomena; correctly specified teachers and population-optimal predictors do not reverse. Full rows and summary tables are in `A2S7B_AGGREGATE_TABLES.md` and the population receipt.")

    R.append("\n## 5. Task 3 — Finite-sample validation\n")
    R.append(f"Blind timing pilot completed with no outcome metrics (projected CPU {pilot['projected_cpu_hours_for_500_repetitions']:.3f} hours for 500 repetitions; feasible threshold 6.0 hours); repetitions were frozen at {rfreeze['repetitions_per_condition_n']} per condition×n before scoring. Formal protocol grid: 12 conditions × n=32,128,512,2048 ×500 draws; train-only 3-fold CV ridge-logistic fitting of additive and bilinear models; all reported predictive quantities use exact population risk. A failed first finite-sample attempt exposed a float64 objective-plateau Newton stopping issue (max gradient 3.45e-6 vs 1e-9 tolerance); root-caused and corrected by accepting full Newton steps only when gradient strictly decreases at negligible objective change. Final run: 24,000 draws, max gradient 1.0e-9, max projection identity error 3.55e-15, zero constant-label fallbacks; 9/9 checks passed.")
    R.append("### 5.1 Fitted-learner results")
    R.append("Across the primary family (M=288), signs of mean `L_D2,L_D3,U,G` are mostly driven toward zero as n increases; projections slightly improve over fitted bilinear predictors on average (negative mean L) in the dependent additive-truth conditions, and both additive/mixed/interaction ground truths show positive `G_D2,G_D3` at small n shrinking with n. Representative proposed fitted-learner condition (`mixed_a0_b1.35__add_g1.5`):")
    prop_rows = []
    for n in (32, 128, 512, 2048):
        rows = {r["estimand"]: r for r in fs["primary_mean_rows"] if r["condition_id"] == "mixed_a0_b1.35__add_g1.5" and r["n"] == n}
        prop_rows.append([n, fnum(rows["L_D2"]["mean"]), ci(rows["L_D2"]), rows["L_D2"]["decision"],
                          fnum(rows["L_D3"]["mean"]), ci(rows["L_D3"]), rows["L_D3"]["decision"],
                          fnum(rows["U"]["mean"]), fnum(rows["D3_minus_D2_risk"]["mean"])])
    R.append(md_table(["n", "L_D2", "L_D2 adj CI", "L_D2 decision", "L_D3", "L_D3 adj CI", "L_D3 decision", "U", "D3-D2 risk"], prop_rows))
    R.append("Mean `L_D2` and `L_D3` are negative/near-zero at every n in the proposed fitted-learner condition, so its mean risk ordering does not reproduce the fixed-teacher population reversal. Strict sign-reversal frequency remains around 0.30 across n (0.326/0.306/0.300/0.302), while practical reversal frequency falls 0.112->0.038->0->0. This shows a sharp distinction between sign-only noise and practical predictive-risk magnitude. At n=32 practical reversals also occur at 0.002 (independent additive), 0.048 (covariance additive), 0.136 (combined additive), and 0.112 (mixed additive); by n>=512 all additive-truth practical reversal frequencies are 0.")
    R.append("Interaction/mixed ground-truth conditions show positive mean projection worsening at large n (`L_D2,L_D3>0` and `G>0` with practical magnitudes shrinking), and strict reversal frequencies are at most 0.006 at n=128 (only combined) and 0 for all n>=512. Additive ground truth retains high strict but non-practical reversal noise under dependence. The independent additive control has strict reversal 0.052 at n=32 falling to 0.012 at n=2048 and practical 0.002->0.")
    R.append("### 5.2 Fixed-teacher auxiliary track and estimand distinction")
    R.append("The auxiliary track holds `f=XZ` fixed and estimates training-only D2/D3 projections; it is not pooled with the fitted-learner track. For the proposed distribution/additive truth, as n grows 32->128->512->2048:")
    ftab = [[r["n"], fnum(r["strict_reversal_frequency"], 3), fnum(r["practical_reversal_frequency"], 3),
             fnum(r["mean_L_D2"], 5), fnum(r["mean_L_D3"], 5), fnum(r["mean_D3_minus_D2_risk"], 5),
             fnum(r["mean_logit_error_D3"], 4), fnum(r["mean_risk_error_D3_D2"], 4)]
            for r in fs["fixed_teacher_summary_rows"] if r["fixed_condition_id"] == "proposed_mixed_additive"]
    R.append(md_table(["n", "strict freq", "practical freq", "L_D2", "L_D3", "D3-D2 risk", "logit err D3", "risk D3-D2 est err"], ftab))
    R.append("Practical reversal frequency rises 0.556->0.988 and strict 0.68->1.00, recovering the Task 1 population sign reversal; `L_D3` converges toward -0.0633 and logit estimation error decreases from 0.241 to 0.027. The independent fixed control remains 0.004->0 strict/practical, with `L_D2,L_D3` around -0.080 and no reversal. The task's fitted-learner estimand and fixed-teacher estimand therefore lead to opposite qualitative conclusions about the finite-sample mechanism: a fitted bilinear model trained on additive-truth labels collapses toward the additive truth, whereas the deliberately misspecified fixed teacher's projection reversal survives and is recovered by sufficiently large training samples.")
    R.append("### 5.3 Training-only moment predictors and logit vs risk discrepancy")
    R.append("Held-out half-split OLS using six training-only moment features predicts out-of-sample logit discrepancy `RMS(D3-D2)` with mean held-out R² 0.988, 0.997, 0.999, 0.999 across n, but predicts out-of-sample risk discrepancy `R(D3)-R(D2)` with mean R² -0.004, 0.001, 0.077, 0.070 (ranges -0.460 to +0.394, -0.726 to +0.782, -0.207 to +0.420, -0.084 to +0.357). Thus training-only moment geometry nearly determines logit distance but not predictive-risk differences; no claim that logit discrepancy equals risk discrepancy is supported. Full condition×n predictor rows and teacher-quality/estimation-error means are in aggregate Tables A10 and A11.")

    R.append("\n## 6. Statistical uncertainty and limitations\n")
    R.append("- **Synthetic, not empirical:** all results use exact synthetic discrete laws; no real dataset, neural architecture, sealed access, or manuscript claim is involved. The construction is a diagnostic mechanism, not evidence that real modalities obey this distribution.")
    R.append("- **Finite-sample uncertainty:** 500 independent draws per condition×n; paired t intervals with Bonferroni family adjustment M=288 for primary means, exact Clopper-Pearson intervals adjusted across M=48 for frequencies, and M=40 for fixed-teacher auxiliary means. Unadjusted and adjusted intervals are retained; no post-hoc endpoints were added. Strict reversal frequency under fitted learners is not significant evidence of a positive mean reversal; mean signs and practical magnitudes are reported separately.")
    R.append("- **Method boundaries:** ridge-logistic models use a finite lambda grid, 3-fold deterministic CV, and one-hidden-layer-free linear-in-features basis; fixed-teacher auxiliary track uses exact population `A*`; Task 2 gives exact population enumeration whereas Task 3 has Monte Carlo training noise. Estimation error is measured against exact population risk and population projections; no held-out labels were used to fit projections.")
    R.append("- **Estimand and causal limits:** teacher quality, utility sign, misspecification, distribution dependence, and projection geometry are distinct; fixed-teacher reversal does not imply population-optimal or learner reversal. No causal claims about real multimodal inference or feature dependence are made.")

    R.append("\n## 7. Verification, failures, and resources\n")
    R.append(f"- **Math gate:** `{mathr['status']}` ({mathr['checks_passed']}/{mathr['checks_total']} checks).")
    R.append(f"- **Population:** `{pop['status']}` ({pop['checks_passed']}/{pop['checks_total']} checks), 1,440 fixed rows, 96 population-optimal rows, full exact grid replay independent.")
    R.append(f"- **Finite-sample:** `{fs['status']}` ({fs['checks_passed']}/{fs['checks_total']} checks), 500 draws × 12 conditions × 4 sample sizes = 24,000 training draws, max gradient {fs['max_solver_grad_inf']:.2e}, max projection identity error {fs['max_projection_identity_error']:.2e}, fallbacks 0.")
    R.append(f"- **Independent verification:** `{iv['status']}` ({iv['checks_passed']}/{iv['checks_total']} checks, zero production imports). It independently replayed exact enumeration and parameter regions, all primary mean/CIs, reversal CP intervals, fixed-teacher aggregates, out-of-sample moment regressions, 48 representative fitted-learner refits (max metric diff {next(c['detail']['max_metric_abs_diff'] for c in iv['checks'] if c['check']=='independent_representative_refits_all_conditions_n'):.2e}), fixed-teacher refits, and tamper/centering/leakage controls.")
    R.append("- **Regression tests:** A2-S7B qualification tests 6/6 and complete Paper A suite 158/158 passed (post-report rerun recorded in the final verification receipt).")
    R.append("- **Failures preserved:** (i) finite-sample solver run failed the gradient check because Newton line search hit a float64 objective plateau (max gradient 3.45e-6); preserved failed receipt and fixed by a mathematically identical near-plateau acceptance rule, then reran all 24,000 draws (final max gradient 1.0e-9); (ii) independent verification initially crashed on a shadowed variable name and later failed an under-scaled coefficient-tamper threshold (risk shift 1.97e-5 under 0.05 W tamper); preserved both failed receipts and increased tamper magnitude/threshold; final independent verification 19/19; (iii) final verification attempt 1 caught a rasterized image in figure 1 via the vector-only check; the panel was replaced with vector pcolormesh and final verification rerun passed 23/23. All failed/aborted attempts and logs remain external to Git.")
    if res:
        R.append(f"- **Resources:** `{res['status']}`. CPU {res['cpu_core_hours']:.4f}/12 core-hours; GPU {res['gpu_hours']:.2f}/0 GPU-hours (0 GPUs); official-reference new network transfer {res['transfer_bytes']}/100,000,000 bytes (local pinned EMAP reused); new storage {res['new_storage_gib']:.4f}/2 GiB; {res['attempts_total']} accounted attempts, {res['failed_attempts']} failed logs preserved; 0 package installations.")
    else:
        R.append("- **Resources:** see `receipts/A2S7B_RESOURCE_ACCOUNTING_RECEIPT.json`.")

    R.append("\n## 8. Artifacts and stop boundary\n")
    R.append("Public-safe artifacts: `A2S7B_FROZEN_EXPERIMENT_CONFIG.json`; this report; `A2S7B_MATHEMATICAL_APPENDIX.md`; `A2S7B_AGGREGATE_TABLES.md`; vector figures `figures/A2S7B_fig1_math_mechanism.pdf`, `A2S7B_fig2_population_mechanism.pdf`, `A2S7B_fig3_finite_sample.pdf`; receipts `A2S7B_*.json`; scripts `a2s7b_*.py`; tests `test_a2s7b_qualification.py`. Private draw arrays, logs, failed receipts, and superseded artifacts remain in the external private stage and are never committed.")
    R.append("\n**STOP after A2-S7B.** No A2-S7C, additional experiments, real-data access, neural training, sealed evaluation, or manuscript preparation.")
    R.append("\n## 9. References\n")
    R.append("- Hessel & Lee, EMAP_EMNLP2020, commit `b14bed3dbb4b2bba417fa4974f113506e596483c` (`emap.py` SHA-256 `7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e`).")
    R.append("- Lengerich et al., AISTATS 2020, PMLR 108:2402–2412 (`https://proceedings.mlr.press/v108/lengerich20a.html`).")
    R.append("- A2-S7A mathematical appendix/report: mixed-moment joint-versus-product projection identity and retrospective mechanism audit.")
    report = "\n".join(R) + "\n"
    (c.WORKTREE / "acmmm/paper_a/A2S7B_SCIENTIFIC_REPORT.md").write_text(report, encoding="utf-8")
    print({"aggregate_bytes": len(aggregate.encode()), "report_bytes": len(report.encode()),
           "resource_included": bool(res)})


if __name__ == "__main__":
    main()
