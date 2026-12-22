"""Generate the integrated A2-S4D scientific report from public receipts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "acmmm/paper_a"
RECEIPTS = PAPER / "receipts"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(name: str) -> dict[str, Any]:
    return json.loads((RECEIPTS / name).read_text(encoding="utf-8"))


def f(v: Any, nd: int = 4) -> str:
    if v is None:
        return "—"
    return f"{float(v):.{nd}f}"


def table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def main() -> None:
    cfg_sha = sha(PAPER / "A2S4D_DIAGNOSTIC_CONFIG.json")
    freeze = load("A2S4D_PROTOCOL_FREEZE_RECEIPT.json")
    task1 = load("A2S4D_TASK1_RECOVERY_RECEIPT.json")
    t2 = load("A2S4D_TASK2_SYNERGY_DIAGNOSTICS_RECEIPT.json")
    t3 = load("A2S4D_TASK3_MECHANISM_RECEIPT.json")
    t4 = load("A2S4D_TASK4_STATISTICAL_INTERPRETATION_RECEIPT.json")
    iv = load("A2S4D_INDEPENDENT_VERIFICATION_RECEIPT.json")
    res = load("A2S4D_RESOURCE_ACCOUNTING_RECEIPT.json")
    t2map = {(r["condition"], r["model"]): r for r in t2["metrics_table"]}
    t3map = {(r["condition"], r["model"]): r for r in t3["mechanism_condition_model_table"]}
    conditions_syn = ["synergy_d8_n256", "synergy_d8_n1024", "synergy_d32_n256", "synergy_d32_n1024"]
    conditions_all = conditions_syn + ["share_d8_n256", "share_d8_n1024", "share_d32_n256", "share_d32_n1024"]
    models = ["U1", "U2", "A", "B", "C", "D", "F", "A_matched", "B_matched", "F_matched"]
    core = ["A", "B", "C", "D", "F"]

    lines: list[str] = []
    lines.append("# A2-S4D Scientific Report — Interaction Utility and Mechanism Diagnostics\n")
    lines.append("**Stage:** A2-S4D retrospective/exploratory extension of official synthetic CoMM Trifeatures A2-S4 artifacts. "
                 f"**Starting HEAD:** `{task1['starting_head']}` (branch `codex/acmmm-audit`). "
                 "**Official data only:** synthetic Trifeatures; no external/real data, backbone training, package installs, new feature extraction, LSMI, A2-S5, or historical protocol change.\n")
    lines.append(f"**Frozen diagnostic config SHA-256:** `{cfg_sha}`; **freeze receipt:** `{sha(RECEIPTS / 'A2S4D_PROTOCOL_FREEZE_RECEIPT.json')}` "
                 f"(status `{freeze['status']}`, {freeze['condition_count']} seed-condition records, no diagnostic metrics computed before freeze).\n")

    lines.append("## 1. Executive summary and separate evidence-based conclusions\n")
    lines.append("1. **Synergy discrimination — established versus retrained additive A, not versus shared bilinear or conventional CV.** "
                 "Probabilities from C improve held-out synergy AUROC and average precision over retrained additive A in 3/4 cells "
                 "(d8/n1024, d32/n256, d32/n1024; multiplicity-adjusted 95% CIs exclude 0), while d8/n256 is inconclusive. "
                 "C is not distinguishable from B, D, or CV-selected F in any synergy cell (all adjusted AUROC/AP contrasts inconclusive). "
                 "Discrimination remains modest: AUROC 0.51–0.71 and AP 0.10–0.25 against 9.83% positive prevalence.\n")
    lines.append("2. **Interaction-dependent predictive improvement — established only in one high-capacity synergy cell.** "
                 "Fixed-model interaction removal practically worsens NLL for C in only synergy d32/n1024 "
                 "(ΔNLL = +0.03018 nats, adjusted CI [+0.01787, +0.04249]), where C also beats retrained A by +0.02827 nats "
                 "(adjusted CI [+0.01522, +0.04133]). Everywhere else C's interaction-removal penalty is small and inconclusive "
                 "(<0.005-nat practical margin, point estimates ≤0.00502 in the remaining synergy cells and ≤0.0020 in all share cells). "
                 "Broad interaction-dependent improvement is unsupported.\n")
    lines.append("3. **Separate shrinkage is primarily protective, not interaction-enhancing.** On the four multiclass share cells, C beats B by "
                 "+0.3148 to +0.5321 nats (all adjusted CIs above 0; matched-budget B_matched confirms 4/4). B's fitted interaction is huge "
                 "and fragile: interaction RMS fraction ≈1.0 and interaction removal worsens B NLL by +1.17 to +2.29 nats. C suppresses "
                 "interaction (RMS fraction 0.0012–0.045 on share; interaction-removal ΔNLL <0.002), reproduces additive A exactly in "
                 "24/80 cells and shared bilinear B exactly in 18/80 cells, and is materially distinct in 38/80 cells. "
                 "The protective benefit is strongest in multiclass share; genuine interaction utility appears only in synergy d32/n1024.\n")
    lines.append("4. **C versus conventional CV (F): not superior; practically equivalent in 7/8 cells, one inconclusive cell.** "
                 "Primary C-vs-F NLL contrasts are inconclusive in all 8 cells under the 0.005-nat margin. Multiplicity-adjusted TOST "
                 "declares equivalence in 7/8 cells; share d32/n256 is inconclusive (point estimate +0.01522 nats favoring C, adjusted CI "
                 "[-0.00298, +0.03343]). C is practically equivalent to D in all 8/8 cells (exact prediction identity in several cells). "
                 "No evidence supports C superiority over conventional CV or D.\n")
    lines.append("5. **Defensible ACM MM claims.** Claim a bounded mechanism result: separate additive/interaction shrinkage suppresses harmful "
                 "overfit interactions in multiclass fusion and matches conventional CV within ±0.005 nats in most tested cells; a narrow "
                 "interaction-driven synergy gain over additive A is supported only at d=32/n=1024 and does not establish broad superiority "
                 "over shared bilinear fusion or CV. Avoid claims of calibrated probability superiority (MCE is high, slope >1 and positive "
                 "intercept) or external multimedia generality.\n")

    lines.append("## 2. Methods and frozen definitions\n")
    lines.append("- **Task 1 recovery.** Existing cached official synthetic Trifeatures images/features, split/pair manifests, and frozen A2-S4 "
                 "selections were reused without regeneration, feature extraction, or reselection. Selected final models for U1, U2, A, B, C, D, F "
                 "plus matched-budget A_matched, B_matched, F_matched were refit on the exact outer-training prefix with training-only modality-wise "
                 "full-SVD PCA and predicted on all allowed evaluation pairs. Identical selected configurations shared one fit (497 unique fits for "
                 "800 seed-condition-model rows). "
                 f"Recovery parity: {task1['checks_passed']}/{task1['checks_total']} checks passed; max absolute per-seed metric difference "
                 f"{max(task1['max_abs_diff_per_seed_vs_original_results'].values()):.1e} (NLL/Brier/accuracy/balanced accuracy); "
                 f"public aggregate max difference {task1['max_abs_diff_public_aggregate_vs_original_receipt']:.1e}.\n")
    lines.append("- **Task 2 synergy diagnostics.** Positive class is synergy label y=1. Reported definitions are frozen in the diagnostic config: "
                 "AUROC (Mann–Whitney with average ties), stepwise average precision (AP) with prevalence-relative gain/lift, threshold-0.5 recall/"
                 "specificity/precision/F1, positive/negative probability distributions, class-conditional NLL/Brier and weighted contributions, "
                 "unpenalized logistic recalibration intercept/slope via deterministic Newton, 10-bin ECE/MCE/reliability, and macro within-anchor "
                 "AUROC conditioning separately on first-image and second-image anchors. No evaluation-label threshold or recalibration tuning.\n")
    lines.append("- **Task 3 interaction mechanism.** Fitted logits for B/C/D were decomposed in zero-sum class gauge into intercept, additive, and "
                 "interaction components. Full logits were compared with interaction-removed logits without refitting; interaction benefit is "
                 "NLL(removed) − NLL(full) (positive = reliance) and corresponding Brier/AUROC/AP/ECE/accuracy claims. Effective df is the frozen "
                 "A2-S4 binary effective df for synergy; no multiclass effective df was invented. Selected penalties and fallback frequencies come from "
                 "frozen selections/recovery. C-vs-A/B/F probability-distance reproduction uses max absolute class-probability difference thresholds "
                 "1e-10 (exact) and 1e-4 (materially distinct).\n")
    lines.append("- **Task 4 inference.** Paired seed-level t inference over 10 independent generation seeds (df=9), preserving source-image "
                 "dependence; no pair-level independence. Predeclared primary families: model NLL contrasts M=56, mechanism reliance M=24, synergy "
                 "discrimination contrasts M=32; two-sided Bonferroni 95% family-wise intervals. Practical NLL margin 0.005 nats. C-vs-F and C-vs-D "
                 "equivalence uses two one-sided paired t-tests (TOST), margin ±0.005 nats, family M=16 (Bonferroni α=0.05/16 per one-sided test). "
                 "All results are retrospective/exploratory because A2-S4 outcomes were previously observed.\n")

    lines.append("## 3. Task 1 recovered prediction parity\n")
    lines.append(table(
        ["Quantity", "Result"],
        [
            ["Recovered seed-condition cells", "80 (10 seeds × 2 tasks × 2 dims × 2 budgets)"],
            ["Recovered model rows", "800 (10 models per seed-condition)"],
            ["Unique selected final fits executed", str(task1["recovered_unique_final_fits"])],
            ["Parity checks", f"{task1['checks_passed']}/{task1['checks_total']} passed"],
            ["Max per-seed metric difference", "0.0 for NLL, Brier, accuracy, balanced accuracy"],
            ["Max public aggregate difference", f"{task1['max_abs_diff_public_aggregate_vs_original_receipt']:.1e}"],
            ["Independent production imports", str(task1["independent_production_imports"])],
            ["No new splits/regeneration/feature extraction", "verified by pinned hashes and selections"],
        ],
    ))

    lines.append("\n## 4. Task 2 — Synergy discrimination, calibration, and class imbalance\n")
    lines.append("### Table 4.1 Prevalence, training-prevalence baseline, and baseline metrics\n")
    rows = []
    for cond in conditions_syn:
        r = t2map[(cond, "C")]
        rows.append([cond, f(r["positive_prevalence_mean"], 4), f(r["training_positive_prevalence_baseline_mean"], 4),
                     f(r["baseline_nll_mean"], 4), f(r["baseline_brier_mean"], 4), f(r["baseline_accuracy_mean"], 4),
                     f(r["baseline_balanced_accuracy_mean"], 4), f(r["n_eval_mean"], 0)])
    lines.append(table(["Condition", "Eval prev.", "Train prev.", "Base NLL", "Base Brier", "Base acc.", "Base bACC", "Eval n"], rows))
    lines.append("\nPositive prevalence is ~9.83% in every synergy cell while training prevalence is ~10.34–10.39%; the constant training-prevalence "
                 "baseline already attains ~0.90 accuracy but 0.50 balanced accuracy and near-chance AUROC/AP. Thus accuracy is dominated by the negative class.\n")

    lines.append("### Table 4.2 Synergy discrimination and threshold metrics (all recovered models, mean over 10 seeds)\n")
    rows = []
    for cond in conditions_syn:
        for model in models:
            r = t2map[(cond, model)]
            rows.append([cond, model, f(r["nll_mean_mean"]), f(r["auroc_mean"]), f(r["average_precision_mean"]),
                         f(r["ap_gain_over_prevalence_mean"]), f(r["positive_class_recall_mean"]),
                         f(r["specificity_mean"]), f(r["precision_mean"]), f(r["f1_mean"])])
    lines.append(table(["Condition", "Model", "NLL", "AUROC", "AP", "AP−prev", "Recall@.5", "Spec@.5", "Prec@.5", "F1@.5"], rows))

    lines.append("\n### Table 4.3 Calibration and within-anchor ranking (all recovered models, mean over 10 seeds)\n")
    rows = []
    for cond in conditions_syn:
        for model in models:
            r = t2map[(cond, model)]
            rows.append([cond, model, f(r["ece_10bin_mean"]), f(r["mce_10bin_mean"]), f(r["calibration_slope_mean"], 3),
                         f(r["calibration_intercept_mean"], 3), f(r["pred_prob_y1_mean_mean"]),
                         f(r["pred_prob_y0_mean_mean"]), f(r["within_anchor_modality1_auroc_mean"]),
                         f(r["within_anchor_modality2_auroc_mean"])])
    lines.append(table(["Condition", "Model", "ECE", "MCE", "Cal. slope", "Cal. int.", "mean p(y=1)", "mean p(y=0)",
                        "WA-AUROC m1", "WA-AUROC m2"], rows))

    lines.append("\n### Table 4.4 Class-conditional NLL and Brier contributions (core models)\n")
    rows = []
    for cond in conditions_syn:
        for model in core:
            r = t2map[(cond, model)]
            rows.append([cond, model, f(r["nll_y1_mean_mean"]), f(r["nll_y0_mean_mean"]),
                         f(r["nll_y1_contrib_mean"]), f(r["nll_y0_contrib_mean"]),
                         f(r["brier_y1_contrib_mean"]), f(r["brier_y0_contrib_mean"])])
    lines.append(table(["Condition", "Model", "NLL y=1", "NLL y=0", "NLL y=1 contrib.", "NLL y=0 contrib.",
                        "Brier y=1 contrib.", "Brier y=0 contrib."], rows))
    lines.append("\nWeighted class-conditional contributions sum to overall NLL/Brier for every row (identity residual <1e-12). "
                 "Positive-class contributions dominate NLL/Brier; B/C/D/F improve discrimination and positive-class loss modestly over A/U probes "
                 "in some synergy cells, while threshold-0.5 recall/F1 remain near zero because predicted probabilities stay well below 0.5 under "
                 "the ~10% prevalence and regularization. Calibration slopes are mostly 1.1–1.7 with positive intercepts (under-confident odds/"
                 "moderate probabilities) and high MCE despite low ECE; all calibration Newton fits converged.\n")

    lines.append("## 5. Task 3 — Interaction mechanism and reproduction\n")
    lines.append("### Table 5.1 Full versus interaction-removed predictions (B/C/D, mean over 10 seeds)\n")
    rows = []
    for cond in conditions_all:
        for model in ("B", "C", "D"):
            r = t3map[(cond, model)]
            rows.append([cond, model, f(r["full_nll_mean_mean"]), f(r["noint_nll_mean_mean"]),
                         f(r["interaction_benefit_nll_mean"]), f(r["interaction_benefit_brier_mean"]),
                         f(r["interaction_benefit_auroc_mean"]), f(r["interaction_benefit_average_precision_mean"]),
                         f(r["interaction_rms_mean"]), f(r["full_rms_mean"]), f(r["interaction_rms_fraction_mean"]),
                         f(r["gap_noint_vs_A_mean"]), f(r["gap_full_vs_A_mean"])])
    lines.append(table(["Condition", "Model", "Full NLL", "No-int NLL", "ΔNLL benefit", "ΔBrier", "ΔAUROC", "ΔAP",
                        "Int RMS", "Full RMS", "Int frac", "No-int − A", "Full − A"], rows))
    lines.append("\nPositive ΔNLL/ΔBrier/ΔAUROC/ΔAP means the frozen full model benefits from its interaction component; gaps are NLL(model) − NLL(A), "
                 "so negative full − A means C/B/D beats retrained additive A. B carries massive interaction in multiclass share (RMS fraction ≈1; "
                 "removal deeply hurts B), while C's share interactions are almost suppressed and C still strongly beats B. In synergy d32/n1024 all "
                 "three methods rely on interaction (+0.0302 nats, AUROC +≈0.21, AP +≈0.15) and beat A by ~0.028 nats; in other synergy cells "
                 "interaction removal penalties are small/uncertain. This distinguishes model reliance (fixed-fit removal) from retrained additive "
                 "utility (A on identical evaluation pairs): in synergy d32/n1024 C's no-interaction fit is only +0.0019 nats worse than retrained A "
                 "(below practical margin) while full C is −0.0283 nats better than A, localizing the gain to the fitted interaction component.\n")

    lines.append("### Table 5.2 C prediction reproduction and selected configurations\n")
    rep = t3["reproduction_summary"]
    rows = [
        ["All cells (80)", str(rep["categories_overall"]["exact_additive_A"]), str(rep["categories_overall"]["exact_shared_bilinear_B"]),
         str(rep["categories_overall"]["exact_F"]), str(rep["categories_overall"]["near_not_exact"]),
         str(rep["categories_overall"]["materially_distinct"]), str(rep["categories_overall"]["exact_both_A_B"])],
    ]
    for task in ("synergy", "share"):
        c = rep["categories_by_task"][task]
        rows.append([f"{task} (40)", str(c["exact_additive_A"]), str(c["exact_shared_bilinear_B"]), str(c["exact_F"]),
                     str(c["near_not_exact"]), str(c["materially_distinct"]), str(c["exact_both_A_B"])])
    lines.append(table(["Slice", "Exact A", "Exact B", "Exact F", "Near", "Materially distinct", "Exact both"], rows))
    lines.append("\nC selected additive infinity fallback in 24/80 cells (5 synergy, 19 share), equal-penalty diagonal in 18/80 (all synergy), "
                 "and finite separate penalties in 38/80 (17 synergy, 21 share). Exact A reproduction = 24, exact B = 18, exact F = 42; near = 0; "
                 "materially distinct = 38. Probability-distance summaries: synergy mean max-abs diff C−A 0.3021, C−B 0.0112, C−F 0.0060; "
                 "share C−A 0.1313, C−B 0.9805, C−F 0.1313. Thus C frequently collapses to a protected additive/shared-bilinear solution and is "
                 "genuinely distinct when finite separate penalties select asymmetric regularization.\n")

    sel = t3["selected_penalty_and_fallback_summary"]
    lines.append("### Table 5.3 Selected penalties, effective df, and fallback frequencies\n")
    rows = []
    for model in ("A", "B", "C", "D", "F", "A_matched", "B_matched", "F_matched"):
        ed = sel["effective_df_by_task_model"]["synergy"].get(model)
        rows.append([model, f"{ed['mean']:.3f} ± {ed['sd']:.3f}" if ed and ed["mean"] is not None else "—",
                     str(sel["recovered_solver_used_counts_by_model"].get(model, {})),
                     str(sel["recovered_single_class_fallback_counts_by_model"].get(model, 0))])
    lines.append(table(["Model", "Synergy effective df (mean ± SD, n=40)", "Recovered solver counts (80 cells)", "Single-class fallbacks"], rows))
    lines.append(f"\n- C selected penalty configurations: `{sel['C_config_counts']}`; D: `{sel['D_config_counts']}`; "
                 f"F family: `{sel['F_selected_family_frequencies']}`; F_matched family: `{sel['F_matched_selected_family_frequencies']}`.\n")
    lines.append("- Share effective df is null by design because frozen A2-S4 defined effective df only for binary K=2; no multiclass df was invented. "
                 "All recovered single-class fallbacks = 0. Source A2-S4 optimization diagnostics (full inner CV) recorded 39,081 fits, 3 solver fallbacks, "
                 "0 single-class fallbacks, 2,356 SVD-chosen and 1,644 random-chosen rank initializations, and 463/4,000 rank relaxed-gradient acceptances.\n")
    lines.append("- Computational cost is taken from existing A2-S4 receipts to avoid double counting: source experiment CPU 47,489.392s (13.1915h), "
                 "wall 12,405.164s; A2-S4D recovery added 423.209s CPU for 497 unique final fits serving 800 model rows (303 reused fits). "
                 f"Source condition CPU sum {sel.get('source_experiment_condition_cpu_total_s', t3['computational_cost_comparison']['source_experiment_condition_cpu_total_s']):.3f}s; "
                 "no claim of new wall-clock superiority is made.\n")

    lines.append("## 6. Task 4 — Paired seed-level inference and equivalence\n")
    lines.append("### Table 6.1 Primary NLL contrast decisions (C vs comparator; Δ = NLL(comparator) − NLL(C), positive favors C)\n")
    rows = []
    for comp in ("A", "B", "D", "F", "A_matched", "B_matched", "F_matched"):
        c = t4["primary_model_nll_contrast_counts"][comp]
        rows.append([comp, str(c["C_practical_advantage"]), str(c["C_practical_disadvantage"]), str(c["inconclusive"])])
    lines.append(table(["Comparator", "C practical advantage (of 8)", "C practical disadvantage", "Inconclusive"], rows))
    lines.append("\nNon-inconclusive primary NLL contrasts:\n")
    rows = []
    for r in t4["primary_model_nll_contrasts"]:
        if r["decision"] != "INCONCLUSIVE":
            rows.append([r["condition"], r["comparator"], f(r["mean"], 5), f"[{r['ci95_adjusted'][0]:+.5f}, {r['ci95_adjusted'][1]:+.5f}]", r["decision"]])
    lines.append(table(["Condition", "Comparator", "Mean ΔNLL", "Adjusted 95% CI", "Decision"], rows))

    lines.append("\n### Table 6.2 Primary interaction-reliance decisions (Δ = NLL(interaction-removed) − NLL(full), positive = reliance)\n")
    rows = []
    for model in ("B", "C", "D"):
        c = t4["primary_mechanism_reliance_counts"][model]
        rows.append([model, str(c["interaction_reliance_practical"]), str(c["interaction_removal_improves_practical"]), str(c["inconclusive"])])
    lines.append(table(["Model", "Practical reliance (of 8)", "Removal practically improves", "Inconclusive"], rows))
    rows = []
    for r in t4["primary_mechanism_interaction_reliance"]:
        if r["decision"] != "INCONCLUSIVE":
            rows.append([r["condition"], r["model"], f(r["mean"], 5), f"[{r['ci95_adjusted'][0]:+.5f}, {r['ci95_adjusted'][1]:+.5f}]", r["decision"]])
    lines.append("\n" + table(["Condition", "Model", "Mean ΔNLL", "Adjusted 95% CI", "Decision"], rows))

    lines.append("\n### Table 6.3 Primary synergy discrimination contrasts (C minus comparator; adjusted M=32)\n")
    rows = []
    for comp in ("A", "B", "D", "F"):
        for metric in ("auroc", "average_precision"):
            c = t4["primary_synergy_discrimination_counts"][comp][metric]
            rows.append([comp, metric, str(c["C_adjusted_advantage"]), str(c["comparator_adjusted_advantage"]), str(c["inconclusive"])])
    lines.append(table(["Comparator", "Metric", "C adjusted advantage (of 4)", "Comparator advantage", "Inconclusive"], rows))
    rows = []
    for r in t4["primary_synergy_discrimination_contrasts"]:
        if r["decision"] != "INCONCLUSIVE":
            rows.append([r["condition"], r["comparator"], r["metric"], f(r["mean"], 4),
                         f"[{r['ci95_adjusted'][0]:+.4f}, {r['ci95_adjusted'][1]:+.4f}]", r["decision"]])
    lines.append("\n" + table(["Condition", "Comparator", "Metric", "Mean diff", "Adjusted 95% CI", "Decision"], rows))

    lines.append("\n### Table 6.4 Practical equivalence via TOST (margin ±0.005 nats, Bonferroni M=16)\n")
    rows = []
    for r in t4["equivalence_tost"]:
        rows.append([r["comparison"], r["condition"], f(r["mean"], 5),
                     f"[{r['ci_equivalence_adjusted'][0]:+.5f}, {r['ci_equivalence_adjusted'][1]:+.5f}]",
                     "yes" if r["equivalent_adjusted"] else "no", r["decision"]])
    lines.append(table(["Comparison", "Condition", "Mean ΔNLL", "Adjusted equivalence CI", "Equivalent", "Decision"], rows))
    lines.append("\nC vs F: 7/8 equivalence, 0 superior, 1 inconclusive (share d32/n256). C vs D: 8/8 equivalence, 0 superiority. "
                 "Unadjusted TOST gives the same counts. Degenerate zero-difference paired contrasts (exact identical predictions) are correctly "
                 "treated as equivalent within the margin. Failure to reject superiority is never reported as equivalence.\n")

    lines.append("## 7. Evidence-based conclusions (retrospective/exploratory)\n")
    lines.append("1. **Synergy discrimination: partially established.** C's AUROC/AP exceed retrained additive A in 3/4 synergy cells with adjusted "
                 "95% CIs above 0, but not d8/n256 and never significantly above B, D, or CV F. This supports genuine ranking discrimination from "
                 "interaction-aware fusion over additive training in those cells, not a unique discrimination advantage of separate shrinkage.\n")
    lines.append("2. **Interaction-dependent predictive improvement: narrow support only.** C relies on interaction for practical NLL in only "
                 "synergy d32/n1024; five share cells are practically equivalent to A after tiny penalties and all other synergy cells inconclusive. "
                 "In that one cell C beats A by +0.02827 nats and interaction removal costs +0.03018 nats, while C's no-interaction fixed additive "
                 "fit is only ~0.0019 nats worse than retrained A; the gain is specifically interaction-dependent there. General interaction-utility "
                 "claim is unsupported.\n")
    lines.append("3. **Shrinkage protection vs interaction enhancement.** The dominant effect is protective: B's large shared interaction is harmful "
                 "in multiclass share (huge B interaction RMS, huge no-interaction NLL penalty, and C beats B by 0.315–0.532 nats across all share "
                 "cells) while C's selected interaction is nearly zero or additive fallback in most cells. Separate shrinkage is not globally "
                 "anti-interaction: in synergy d32/n1024 it retains and relies on a real interaction component.\n")
    lines.append("4. **C versus conventional CV.** No superiority evidence (0/8 practical advantages, 0 disadvantages); adjusted TOST equivalence "
                 "holds in 7/8 cells and is inconclusive only in share d32/n256. C versus D is equivalent in 8/8 cells. Defensible claim: comparable "
                 "to conventional CV within the prespecified margin in 7/8 cells, not superior; one cell unresolved.\n")
    lines.append("5. **ACM MM defensibility.** Present as a mechanistic diagnostic of when separate interaction shrinkage helps (protecting against "
                 "harmful multiclass interactions and matching CV) and when genuine interaction utility appears (high-capacity synergy), with explicit "
                 "negative/equivocal results. Do not claim broad interaction superiority, probability-calibration superiority, or real-data generality. "
                 "A prospective external-real-data study would require separate authorization and is outside A2-S4D.\n")

    lines.append("## 8. Independent verification, controls, tests, and resources\n")
    lines.append(f"- **Independent verification receipt (`A2S4D_INDEPENDENT_VERIFICATION_RECEIPT.json`, SHA `{sha(RECEIPTS / 'A2S4D_INDEPENDENT_VERIFICATION_RECEIPT.json')}`):** "
                 f"`{iv['status']}`, {iv['checks_passed']}/{iv['checks_total']} checks passed, zero production imports. Replayed "
                 f"{iv['replay_scope']['task2_rows']} Task 2 rows, {iv['replay_scope']['task2_reliability_rows']} reliability-bin rows, "
                 f"{iv['replay_scope']['task2_secondary_contrast_rows']} secondary contrasts, {iv['replay_scope']['task3_mechanism_rows']} mechanism rows, "
                 f"{iv['replay_scope']['task4_model_contrast_rows']} model NLL contrasts, {iv['replay_scope']['task4_reliance_rows']} reliance rows, "
                 f"{iv['replay_scope']['task4_synergy_discrimination_rows']} synergy discrimination rows, and "
                 f"{iv['replay_scope']['task4_equivalence_rows']} TOST rows (metric tolerance 1e-7).\n")
    rp = iv["representative_refit_parity"]
    lines.append(f"- **Representative independent refits:** {len(rp['conditions'])} conditions × {len(rp['models_per_condition'])} models "
                 f"({', '.join(rp['conditions'])}): all optimizers successful; PCA hashes match frozen manifest; max absolute probability difference "
                 f"`{rp['max_abs_probability_diff']:.3e}` and max metric difference `{rp['max_abs_metric_diff']:.3e}` (tolerances 1e-4). "
                 f"Positive/negative controls and fail-closed tamper-detection controls all passed ({len(iv['fail_closed_checks'])} fail-closed controls).\n")
    lines.append("- **Regression tests:** additive A2-S4D tests 7/7 passed; complete Paper A suite 132/132 passed (including all historical A0–A2-S4 tests), "
                 "no package installs. Failed/interrupted development and verifier attempts are preserved in external stage logs; superseded public receipts "
                 "are preserved externally.\n")
    cpu = res["cpu_seconds"]; st = res["storage"]
    lines.append(f"- **Resources (status `{res['status']}`):** {cpu['total_cpu_hours']:.4f} CPU-core-hours total estimate against 4.0h cap "
                 f"(measured completed/failed attempts {cpu['measured_attempt_cpu_s']:.2f}s + conservative pre-attempt overhead "
                 f"{cpu['pre_attempt_overhead_estimate_s']:.1f}s + accounting self {cpu['accounting_script_self_cpu_s']:.3f}s); "
                 f"{res['attempts_count']} attempts counted including {res['failed_attempts_count']} failed attempts with preserved logs. "
                 f"GPU 0/0h; source/weight transfer 0B (cap 0B); new storage {st['new_storage_gib_total']:.4f} GiB against 1GiB cap "
                 f"(external stage {st['external_stage_bytes']:,} bytes; public A2-S4D additions {st['public_A2S4D_files_bytes']:,} bytes). "
                 "Private predictions/features/manifests remain external and never committed.\n")

    lines.append("## 9. Limitations and stop boundary\n")
    lines.append("- Retrospective/exploratory diagnostic of already observed A2-S4 synthetic outcomes; not a prospective confirmation and not evidence on "
                 "real multimedia data, CoMM pretraining, backbone training, LSMI, or selector optimization.\n"
                 "- Reduced A2-S4 design only (synergy and share tasks, d={8,32}, n={256,1024}, 10 seeds); no unique1/unique2; E1/E4 rank models not "
                 "recovered; rank cost/fallback numbers are reused from receipts.\n"
                 "- Synergy positive prevalence ~9.83% makes accuracy and threshold-0.5 F1/recall misleading as sole utility measures; probabilities are "
                 "under-confident by calibration slope>1 and high MCE, and no recalibration/threshold optimization was performed on evaluation labels.\n"
                 "- C/D/F share many exact selected fits (wrapper reuse; C exact B 18, exact A 24, near 0). Equivalence can reflect identical predictions "
                 "as well as statistical similarity and does not imply equality outside the ±0.005-nat margin. share d32/n256 remains inconclusive.\n"
                 "- Strict multiplicity-adjusted intervals leave most synergy discrimination contrasts vs B/D/F and most model contrasts inconclusive; "
                 "descriptive point estimates (e.g., share d32/n256 C−F +0.0152) are exploratory only. No new selector was introduced.\n"
                 "- **Stop boundary:** STOP after A2-S4D. No A2-S5, external/real data, new downloads, backbone or CoMM training, LSMI, selector revival, "
                 "historical protocol modification, unrelated branches, or TIL-2 without separate explicit approval.\n")

    lines.append("## 10. Reproducibility and artifact pointers\n")
    lines.append("- Public code: `a2s4d_{common,run_logged,preflight,protocol_freeze,recover_predictions,task1_parity,metrics,diagnostics,independent_verification,resource_accounting,write_report}.py`; "
                 "tests `acmmm/paper_a/tests/test_a2s4d_diagnostics.py`.\n")
    lines.append("- Public config/receipts: `acmmm/paper_a/A2S4D_DIAGNOSTIC_CONFIG.json` and `acmmm/paper_a/receipts/A2S4D_*.json` "
                 "(preflight, protocol freeze, task1 recovery parity, task2 synergy diagnostics, task3 mechanism, task4 statistical interpretation, "
                 "independent verification, resource accounting, final verification).\n")
    lines.append("- External private stage `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4d/`: "
                 "recovered prediction arrays, private detailed diagnostics, attempt ledger/manifest, feature/checkpoint source references, and all logs/superseded receipts. "
                 "Never committed; public receipt contains aggregate results and hashes only.\n")

    out = PAPER / "A2S4D_SCIENTIFIC_REPORT.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"report_sha256": sha(out), "bytes": out.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
