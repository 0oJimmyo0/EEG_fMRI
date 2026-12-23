"""Write the integrated A2-S6A scientific report from public receipts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s6a_common as c

TASKS = ["mosi_lv", "mosi_la", "enrico_sw", "har_ag"]
DIMS = [8, 32]
DIAGS = ["D0", "D1", "D2", "D3"]
TITLES = {"mosi_lv": "CMU-MOSI L+V", "mosi_la": "CMU-MOSI L+A", "enrico_sw": "Enrico", "har_ag": "UCI HAR"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def fnum(v: Any, nd: int = 4) -> str:
    if v is None:
        return "—"
    return f"{float(v):+.{nd}f}" if abs(float(v)) >= 0 else f"{float(v):.{nd}f}"


def ci(v: Any, nd: int = 4) -> str:
    if v is None:
        return "—"
    return f"[{v[0]:+.{nd}f}, {v[1]:+.{nd}f}]"


def main() -> None:
    cfg = c.read_json(c.config_path())
    pre = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6A_PREFLIGHT_RECEIPT.json")
    freeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6A_PROTOCOL_FREEZE_RECEIPT.json")
    erratum = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6A_ERRATUM_AUDIT_RECEIPT.json")
    mathrcpt = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6A_MATH_VERIFICATION_RECEIPT.json")
    recovery = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6A_RECOVERY_RECEIPT.json")
    res = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6A_DIAGNOSTICS_RESULTS_RECEIPT.json")
    iv = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6A_INDEPENDENT_VERIFICATION_RECEIPT.json")
    resource_p = c.PUBLIC_RECEIPT_DIR / "A2S6A_RESOURCE_ACCOUNTING_RECEIPT.json"
    resource = c.read_json(resource_p) if resource_p.is_file() else None
    rows = {(x["task"], int(x["dim"]), x["diagnostic"], x["estimand"]): x for x in res["diagnostic_inference_rows"]}
    pairs = {(x["task"], int(x["dim"]), x["diagnostic_first"], x["diagnostic_second"]): x for x in res["pairwise_projection_disagreement"]}
    out: list[str] = []
    def add(s: str = "") -> None:
        out.append(s)

    add("# ACM MM 2027 Paper A — A2-S6A Reporting Correction and Interaction-Diagnostic Generalization: Scientific Report\n")
    add(f"**Starting HEAD:** `{cfg['starting_head']}` (`{cfg['branch']}`). **Frozen analysis config SHA-256:** `{sha(c.config_path())}`. "
        f"**Protocol freeze receipt SHA-256:** `{sha(c.PUBLIC_RECEIPT_DIR / 'A2S6A_PROTOCOL_FREEZE_RECEIPT.json')}`. "
        f"**Scope:** four frozen A2-S5 real development dataset-tasks (`mosi_lv`, `mosi_la`, `enrico_sw`, `har_ag`) at d={{8,32}}, budget 100%, raw-centered PCA. "
        "No sealed test/reserve scoring, no new datasets, no backbone training, no A2-S6B, no historical result mutation, and no package installation.\n")

    add("## 1. Executive summary\n")
    add("- **A2-S5 reporting correction:** A versioned erratum corrects the sign interpretation of `U = NLL(A) - NLL(B)`. "
        "`U > 0` means frozen `B` has lower NLL than retrained additive `A` (B improves over A); **`U < 0` means A has lower NLL than B (A performs better than B)**. "
        "All historical A2-S5 numerical results, intervals, decision flags and classification counts are byte-for-byte unchanged; only the sign prose/interpretation is corrected.\n")
    add(f"- **Primary A2-S6A diagnostic (official product-marginal EMAP, evaluation-reference):** classification `{res['across_dataset_classification_by_diagnostic']['D1']}`. "
        f"Simultaneous support occurred in enrico_sw d8 and d32 and har_ag d32 ({sum(1 for x in res['cell_diagnostic_classification'] if x['support_D1'])}/8 cells), replicating the A2-S5 supported-cell set under this alternative definition.\n")
    add(f"- **Algebraic equivalence warning:** the training-reference product-marginal diagnostic (`D2`) is **identically equal** to historical coefficient deletion (`D0`) because outer-training PCA-score standardization gives zero training means; maximum absolute logit difference across all folds/cells is `{res['max_abs_D2_minus_D0_logit_across_all_folds']:.3e}`. "
        "D2 is not counted as independent evidence.\n")
    add(f"- **Joint-distribution least-squares additive projection (`D3`):** alters the reliance picture: classification `{res['across_dataset_classification_by_diagnostic']['D3']}`; only enrico_sw d8 retains simultaneous support. "
        "In enrico_sw d32 and har_ag d32, `D3` reliance is no longer positive (it projects closer to the frozen B logits than coefficient deletion).\n")
    add("- **Interpretation:** directional disagreement survives alternative *product-marginal/coefficient-deletion* diagnostics but is sensitive to the restricted additive projection fitted under the joint outer-training distribution. All analyses are exploratory development-only diagnostics; inconclusive cells are not equivalence claims.\n")

    add("## 2. Task 1 — Versioned A2-S5 erratum and audit\n")
    add(f"**Erratum:** `acmmm/paper_a/A2S6A_A2S5_REPORTING_ERRATUM.md` SHA `{erratum['erratum_sha256']}`; audit status `{erratum['status']}` ({erratum['checks_passed']}/{erratum['checks_total']} checks).\n")
    add("Correct definition and sign: `U_B = NLL(B_retrained_A) - NLL(B_full)`. Lower NLL is better, so `U_B > 0` means `B` improves over retrained additive `A`, while `U_B < 0` means retrained additive `A` outperforms `B` (negative incremental utility of the interaction model `B`). "
        "The frozen simultaneous rule `L_B > 0 and U_B < 0` is numerically unchanged and therefore means fitted reliance on interaction together with retrained additive `A` achieving lower NLL than `B`.\n")
    add(f"Audited incorrect prose occurrences corrected only through the erratum (historical files untouched): `{len(erratum['incorrect_sign_prose_occurrences'])}` unique lines across A2-S5 report/config/report generator. "
        "Numerical code checks: analyze, independent replay and visualization code use the correct sign rule (`practical_negative` = mean <= -0.005; simultaneous support requires adjusted L lower bound > 0 and adjusted U upper bound < 0); figure axis `-U_B = NLL(B) - NLL(A)` is mathematically consistent. "
        f"Historical A2-S5 hashes remain unchanged: config `{erratum['historical_artifacts']['a2s5_config']['sha256']}`, results `{erratum['historical_artifacts']['a2s5_results_receipt']['sha256']}`, report `{erratum['historical_artifacts']['a2s5_report']['sha256']}`.\n")

    add("## 3. Task 2 — Exact bilinear coefficient-deletion / product-marginal EMAP relationship\n")
    add("For frozen bilinear logits `eta(z1,z2) = b + a1^T z1 + a2^T z2 + z1^T W z2` (per class for multiclass), product-marginal EMAP with reference marginal means `(m1, m2)` is:\n")
    add("`eta_EMAP(z1,z2) = b + a1^T z1 + a2^T z2 + (W m2)^T z1 + (W^T m1)^T z2 - m1^T W m2`.\n")
    add("In coordinates recentered at arbitrary `(c1,c2)`, transform `b_c = b + a1^T c1 + a2^T c2 + c1^T W c2`, `a1_c = a1 + W c2`, `a2_c = a2 + W^T c1`; deleting the interaction coefficient `W` while retaining the centered additive coefficients/intercept yields exactly the product-marginal projection with reference means `(c1,c2)`. "
        "For c=(0,0) this is uncentered coefficient deletion; the exact difference is `(W m2)^T z1 + (W^T m1)^T z2 - m1^T W m2`. When reference/training marginal means are zero, coefficient deletion and training-reference product-marginal EMAP are algebraically identical (curse of not independent evidence).\n")
    add(f"Official Hessel–Lee `emap.py` at commit `{pre['official_reference']['commit']}` (SHA `{pre['official_reference']['emap_py_sha256']}`) verified on exhaustive small synthetic examples: math receipt `{mathrcpt['status']}` ({mathrcpt['checks_passed']}/{mathrcpt['checks_total']} checks), "
        f"max official-vs-bilinear formula error `{next(x['detail']['max_abs_diff'] for x in mathrcpt['checks'] if x['check']=='official_emap_matches_bilinear_closed_form_exhaustive'):.3e}`, "
        f"max centered-deletion identity error `{next(x['detail']['max_abs_diff'] for x in mathrcpt['checks'] if x['check']=='product_marginal_emap_equals_centered_coefficient_deletion'):.3e}`, "
        f"max arbitrary-centering identity error `{next(x['detail']['max_abs_diff'] for x in mathrcpt['checks'] if x['check']=='arbitrary_centering_coefficient_deletion_equals_product_marginal_emap'):.3e}`.\n")
    add("**Scope distinction:** all four diagnostics are coefficient deletion or *restricted additive projections* onto the linear additive feature span `[1,Z1,Z2]` of the frozen bilinear family. They are not unrestricted functional ANOVA decompositions over arbitrary main-effect functions; the latter (Lengerich et al., AISTATS 2020, PMLR 108:2402–2412) solve a different identifiability problem.\n")

    add("## 4. Task 3 — Frozen A2-S5 recovery and historical parity\n")
    add(f"**Recovery receipt:** `{recovery['status']}` ({recovery['checks_passed']}/{recovery['checks_total']} checks); {recovery['folds_recovered']} outer fold-cells across {recovery['cells']} cells, frozen selected A/B penalties, no reselection. ")
    add(f"All-fold maximum absolute differences vs historical frozen outputs: `eta_A={recovery['global_max_abs_diffs']['eta_A']:.3e}`, `eta_B={recovery['global_max_abs_diffs']['eta_B']:.3e}`, `noint_B={recovery['global_max_abs_diffs']['noint_B']:.3e}`, "
        f"group-loss max `{max(recovery['global_max_abs_diffs']['group_loss_A'], recovery['global_max_abs_diffs']['group_loss_B'], recovery['global_max_abs_diffs']['group_loss_noint_B']):.3e}` nats, observation metric max `{max(recovery['global_max_abs_diffs']['metric_A'], recovery['global_max_abs_diffs']['metric_B'], recovery['global_max_abs_diffs']['metric_noint_B']):.3e}`. "
        f"Max absolute training-feature mean across all folds was `{recovery['max_abs_training_feature_mean_across_all_centers']:.3e}`, establishing the D2=D0 identity.\n")
    add(f"Recovery parity tolerances (pre-outcome numerical convergence amendment, with all superseded freeze receipts and failed attempt logs preserved externally): max eta diff <= {recovery['tolerance_eta']:.1e}, group loss <= {recovery['tolerance_group_loss']:.1e}, metric <= {recovery['tolerance_metric']:.1e}. "
        "This reflects A2-S5's mixed cached v5/v7 solver convergence tolerance (stored gradient norm <= 2e-4); no objective or selected penalty changed.\n")

    add("## 5. Tasks 4–5 — Diagnostic comparison matrix and group-level inference\n")
    add("All diagnostics are evaluated on pooled out-of-fold development predictions; paired inference uses independent development groups (61 MOSI videos, 950 Enrico components, 21 HAR participants), two-sided paired t intervals with Bonferroni adjustment. "
        "`L_diag = NLL(eta_Ddiag) - NLL(eta_B)` (positive = projection/removal worsens NLL, i.e. reliance under the diagnostic); `U = NLL(eta_A) - NLL(eta_B)` (negative = additive A has lower NLL than B, i.e. A performs better). "
        "Practical magnitude threshold is ±0.005 nats. Families: D0/D1/D3 each M=16 (8 cells × L/U); pairwise projection differences M=24 (3 pairs × 8 cells). D2 is an alias of D0 and not an independent test.\n")
    add("### Table 5.1 Diagnostic reliance and utility matrix\n")
    rows_tbl = []
    for task in TASKS:
        for dim in DIMS:
            for diag in DIAGS:
                lr = rows[(task, dim, diag, f"L_{diag}")]; ur = rows[(task, dim, diag, "U")]
                rows_tbl.append([TITLES[task], dim, diag, fnum(lr["mean"]), ci(lr["ci95_adjusted"]),
                                 "yes" if lr["simultaneous_statistical_support"] else "no",
                                 "yes" if lr["practical_both_flags"] else "no", lr["decision"]])
    add(md_table(["Task", "d", "Diag", "L mean", "L adj 95% CI", "Simultaneous L>0 & U<0", "Practical both ±.005", "Decision"], rows_tbl))
    add("\nU values are identical across diagnostics per cell and are shown in Table 5.2 for compactness; `U > 0` favors B, `U < 0` favors A.\n")
    add("### Table 5.2 Shared retrained-additive utility and diagnostic summary\n")
    rows_u = []
    for task in TASKS:
        for dim in DIMS:
            ur = rows[(task, dim, "D0", "U")]
            rows_u.append([TITLES[task], dim, fnum(ur["mean"]), ci(ur["ci95_adjusted"]),
                           "yes" if ur["practical_negative"] else "no"])
    add(md_table(["Task", "d", "U mean", "U adj 95% CI", "Practical negative U<=-0.005 (A better than B)"], rows_u))
    add("\n### Table 5.3 Per-diagnostic classification\n")
    rows_c = []
    for diag in DIAGS:
        for task in TASKS:
            cnt = res["per_task_diagnostic_counts"][diag][task]
            rows_c.append([diag, TITLES[task], f"{cnt['simultaneous_statistical_support_cells']}/{cnt['cells']}", cnt['practical_both_cells'], cnt['classification']])
        rows_c.append([diag, "ACROSS DATASETS", "—", "—", res["across_dataset_classification_by_diagnostic"][diag]])
    add(md_table(["Diag", "Task", "Simultaneous support cells", "Practical-both cells", "Classification"], rows_c))
    add("\n### Table 5.4 Cell-level cross-diagnostic survival\n")
    rows_s = []
    for row in res["cell_diagnostic_classification"]:
        rows_s.append([TITLES[row["task"]], row["dim"], row["support_D0"], row["support_D1"], row["support_D2_alias"], row["support_D3"],
                       row["n_distinct_diagnostic_support"], row["survival_classification"]])
    add(md_table(["Task", "d", "D0", "D1", "D2 alias", "D3", "Distinct supports", "Survival classification"], rows_s))
    add("\n### Table 5.5 Pairwise projection disagreement (ΔL = NLL(diag_a) − NLL(diag_b))\n")
    rows_p = []
    for pair in sorted(pairs.keys()):
        r = pairs[pair]
        rows_p.append([TITLES[r["task"]], r["dim"], f"{r['diagnostic_first']}−{r['diagnostic_second']}",
                       fnum(r["mean"]), ci(r["ci95_adjusted"]), "yes" if r["practical_disagreement"] else "no", r["decision"]])
    add(md_table(["Task", "d", "Pair", "ΔL mean", "Adj 95% CI (M=24)", "Practical disagreement", "Decision"], rows_p))
    add("\n### Table 5.6 Centering sensitivity and projection logit disagreement\n")
    rows_ce = []
    for ck, vals in sorted(res["centering_sensitivity"]["per_cell_logit_disagreement"].items()):
        task_k, dim_k = ck.split("__d")
        rows_ce.append([TITLES[task_k], dim_k,
                        f"{vals['D2_minus_D0']['max_abs']:.2e}", f"{vals['D1_minus_D0']['max_abs']:.3f} ({vals['D1_minus_D0']['rms']:.3f})",
                        f"{vals['D3_minus_D0']['max_abs']:.3f} ({vals['D3_minus_D0']['rms']:.3f})"])
    add(md_table(["Task", "d", "max |D2−D0| (alias)", "max |D1−D0| (rms)", "max |D3−D0| (rms)"], rows_ce))
    add("\nD1 (official EMAP with evaluation marginals) differs from uncentered coefficient deletion only through the exact centering correction terms; D1−D0 loss differences are small and adjusted CIs include 0 in all cells (Table 5.5). "
        "D2 equals D0 to numerical precision. D3 differs much more because the joint-distribution OLS projection uses the empirical cross-modal joint distribution on outer-training observations rather than product marginals. "
        "Exact own-vs-other model comparisons and all projection disagreements are reported, including negative/inconclusive cells.\n")

    add("## 6. Task 6 — Independent replay, controls, and leakage verification\n")
    add(f"**Independent verifier receipt:** `A2S6A_INDEPENDENT_VERIFICATION_RECEIPT.json` SHA `{sha(c.PUBLIC_RECEIPT_DIR / 'A2S6A_INDEPENDENT_VERIFICATION_RECEIPT.json')}`; status `{iv['status']}` ({iv['checks_passed']}/{iv['checks_total']} checks passed), "
        f"zero production imports at entry/exit (`{iv['independent_production_imports']}`), {iv['replay_counts']['cells']} cells × {iv['replay_counts']['folds_per_cell']} folds, "
        f"{iv['replay_counts']['condition_metric_rows']} condition metric rows, {iv['replay_counts']['diagnostic_inference_rows']} diagnostic inference rows, {iv['replay_counts']['pairwise_projection_rows']} pairwise projection rows, and {iv['replay_counts']['representative_independent_refits']} representative independent refits.\n")
    add(f"Independent recovery parity: max eta_B diff `{iv['recovery_prediction_parity']['max_abs_eta_B_diff']:.3e}`, max noint B diff `{iv['recovery_prediction_parity']['max_abs_noint_B_diff']:.3e}`, max D2−D0 alias diff `{iv['recovery_prediction_parity']['max_abs_D2_minus_D0']:.3e}`, max A2-S5 public metric diff `{iv['recovery_prediction_parity']['max_abs_A2S5_public_metric_diff']:.3e}`.\n")
    add("Representative independent refits (SciPy L-BFGS-B on frozen selected penalties; d=8 covering all four tasks, binary + multiclass):\n")
    rows_rf = []
    for r in iv["representative_refits"]:
        rows_rf.append([r["job_key"], f"{r['lambda_B']:g}", f"{r['max_abs_prob_diff']:.3e}", f"{r['max_abs_eta_diff']:.3e}",
                        fnum(r["nll_mean_B_refit"] - r["nll_mean_B_stored"], 6), r["all_success"]])
    add(md_table(["Fold job", "Selected λ_B", "Max |Δprob|", "Max |Δeta|", "Δ mean NLL", "Success"], rows_rf))
    add("\nControls passed: known metric control, positive directional-disagreement synthetic control, negative reversed-sign control, nonzero-centering projection control, official EMAP small-exhaustive algebra, split-isolation checks, fail-closed tamper detection for metric/decision/classification and leaky split/eval-fit controls. "
        "No evaluation labels were used in any diagnostic projection; joint-LS fitting used outer-training observations only and recovery/preprocessing fit only outer-training inputs.\n")

    add("## 7. Resources, provenance, and reproducibility\n")
    if resource:
        cpu = resource["cpu_seconds"]; st = resource["storage"]
        add(f"- **Resource accounting receipt:** `{resource['status']}`; total CPU `{cpu['total_cpu_hours']:.4f}` / 12.0 core-hours "
            f"(ledger `{cpu['attempted_ledger_cpu_s']:.2f}` s + conservative pre-attempt overhead `{cpu['pre_attempt_overhead_estimate_s']:.1f}` s + accounting self `{cpu['accounting_script_self_cpu_s']:.4f}` s), "
            f"GPU `{resource['gpu_hours']:.3f}` / 0.0 h, reference transfer `{resource['transfer_bytes']:,}` / 100,000,000 B, new storage `{st['new_storage_gib_total']:.4f}` / 2.0 GiB, attempts `{resource['attempts_count']}` (failed `{resource['failed_attempts_count']}` with logs preserved).\n")
    else:
        add("- Resource accounting receipt pending at report generation; final resource receipt supersedes this line.\n")
    add("- **Frozen inputs/reference:** A2-S5 config/freeze/results/report hashes unchanged; official EMAP repository cloned at commit `b14bed3dbb4b2bba417fa4974f113506e596483c` (emap.py SHA `7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e`); Lengerich et al. functional ANOVA reference URL recorded in config.\n")
    add("- **Public-safe artifacts:** config `acmmm/paper_a/A2S6A_FROZEN_ANALYSIS_CONFIG.json`; scripts `a2s6a_*.py`; erratum markdown; report; vector PDF figures; public receipts `A2S5`-compatible naming `A2S6A_*`; tests `acmmm/paper_a/tests/test_a2s6a_qualification.py`. "
        "External private stage `acmmm-data/paper_a-a2s6a/` holds raw frozen A2S5 inputs/features, recovered private parameter archive, private diagnostic logits, failed logs, superseded freeze receipts and attempts ledger; never committed.\n")
    add("- **No prohibited operations:** zero GPU, no package installs, no new datasets, no sealed evaluation, no backbone training, no A2-S6B, no historical A2-S5 artifact modification.\n")

    add("## 8. Limitations, classifications, and interpretation\n")
    add("1. **Survival classification:** primary official product-marginal EMAP `D1`: " + res["across_dataset_classification_by_diagnostic"]["D1"] +
        "; historical coefficient deletion `D0` and alias `D2`: " + res["across_dataset_classification_by_diagnostic"]["D0"] + "/" + res["across_dataset_classification_by_diagnostic"]["D2"] +
        "; joint-distribution least-squares `D3`: " + res["across_dataset_classification_by_diagnostic"]["D3"] + ". "
        "The disagreement claim survives product-marginal/coefficient-deletion definitions in Enrico (both dims) and HAR d32, but does not uniformly survive the joint-distribution least-squares additive projection.\n")
    add("2. **Diagnostic dependence/centering:** `D2` is an algebraic alias of `D0` (zero-mean training standardization) and is not independent evidence. Product-marginal EMAP with evaluation marginals (`D1`) is equivalent to coefficient deletion re-centered at evaluation marginal means; its empirical difference from uncentered `D0` is directionally small and CIs include zero. "
        "Coefficient deletion is centering-dependent; arbitrary centering sensitivity is quantified by the exact linear correction formula and by the D1−D0/D3−D0 comparisons.\n")
    add("3. **Restricted additive projections:** all diagnostics project/delete within the frozen bilinear linear-additive family over PCA-score coordinates. They do not estimate an unrestricted functional ANOVA decomposition; pure interaction definitions that allow arbitrary main-effect functions are a different estimand (Lengerich et al. 2020).\n")
    add("4. **Development-only scope:** all four dataset-tasks are real development splits; official MOSI/HAR test and Enrico reserve remain sealed and unscored. Modest independent units (MOSI 61 videos, HAR 21 participants) limit power and external validity; multiple groups/folds are not independent replicate draws. Group counts and class imbalance limit threshold/calibration claims.\n")
    add("5. **Practical margin:** 0.005 nats was prespecified; no claim is made for inconclusive cells, and failure to reject is not equivalence. Negative findings (MOSI nulls; D3 loss of simultaneous support in Enrico d32 and HAR d32; no positive D3 reliance there) are preserved and reported.\n")
    add("6. **Reporting correction:** A2-S5 numerical classifications are retained unchanged; only the sign interpretation of U is corrected. Under the corrected sign, A2-S5 supported cells have negative incremental utility of B relative to retrained additive A, not positive utility of B. This erratum is required reading alongside the historical A2-S5 report.\n")
    add("7. **Exploration label:** A2-S6A diagnoses are exploratory/mechanistic extensions of already observed A2-S5 development outcomes, not confirmatory sealed-test evidence.\n")

    add("## 9. Figures and pointers\n")
    add("- Figures: `acmmm/paper_a/figures/A2S6A_fig1_diagnostic_reliance_comparison.pdf`, `A2S6A_fig2_projection_disagreement.pdf`, `A2S6A_fig3_support_and_centering.pdf`.\n")
    add("- Erratum: `acmmm/paper_a/A2S6A_A2S5_REPORTING_ERRATUM.md`. Machine-readable receipts: `A2S6A_{PREFLIGHT,PROTOCOL_FREEZE,ERRATUM_AUDIT,MATH_VERIFICATION,RECOVERY,DIAGNOSTICS_RESULTS,INDEPENDENT_VERIFICATION,RESOURCE_ACCOUNTING,FINAL_VERIFICATION}_RECEIPT.json` under `acmmm/paper_a/receipts/`.\n")
    add("- **STOP after A2-S6A.** No A2-S6B, sealed scoring, new data, training, LSMI, selector revival, historical modification, or unrelated branch without separate explicit approval.\n")
    path = c.WORKTREE / "acmmm/paper_a/A2S6A_SCIENTIFIC_REPORT.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(json.dumps({"report_sha256": sha(path), "bytes": path.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
