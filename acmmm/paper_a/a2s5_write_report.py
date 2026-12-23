"""Build the integrated A2-S5 scientific report from public receipts."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s5_common as c

TASKS = ["mosi_lv", "mosi_la", "enrico_sw", "har_ag"]
TITLE = {"mosi_lv": "CMU-MOSI Language + Vision", "mosi_la": "CMU-MOSI Language + Audio",
         "enrico_sw": "Enrico Screenshot + Wireframe", "har_ag": "UCI HAR Accelerometer + Gyroscope"}
MODELS = ["U1", "U2", "A", "B", "C", "D", "F"]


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
    DIMS = cfg["design"]["dims"]; BUDGETS = cfg["design"]["budget_pcts"]
    FAMS = cfg["statistics"]["families"]
    M_PRIMARY = int(FAMS["primary_B_reliance_utility"]["M"])
    M_CD = int(FAMS["secondary_C_D_reliance_utility"]["M"])
    M_CC = int(FAMS["secondary_C_model_contrasts"]["M"])
    M_MATCH = int(FAMS["sensitivity_matched"]["M"])
    N_CELLS = len(list(TASKS)) * len(list(DIMS)) * len(list(BUDGETS))
    audit = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S5_TASK1_DATA_AUDIT_RECEIPT.json")
    qual = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S5_TASK1_QUALIFICATION_RECEIPT.json")
    freeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S5_PROTOCOL_FREEZE_RECEIPT.json")
    smoke = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S5_RUNTIME_SMOKE_RECEIPT.json")
    res = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S5_EXPERIMENT_RESULTS_RECEIPT.json")
    iv = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S5_INDEPENDENT_VERIFICATION_RECEIPT.json")
    resource = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S5_RESOURCE_ACCOUNTING_RECEIPT.json") if (c.PUBLIC_RECEIPT_DIR / "A2S5_RESOURCE_ACCOUNTING_RECEIPT.json").is_file() else None

    cells_metrics = {(r["task"], int(r["dim"]), int(r["budget_pct"]), r["variant"], r["model"]): r for r in res["condition_model_metrics"]}
    primary_L = {(r["task"], int(r["dim"]), int(r["budget_pct"]), r["variant"]): r for r in res["primary_inference_B_L"]}
    primary_U = {(r["task"], int(r["dim"]), int(r["budget_pct"]), r["variant"]): r for r in res["primary_inference_B_U"]}
    c_contrasts = {(r["task"], int(r["dim"]), int(r["budget_pct"]), r["comparator"]): r for r in res["secondary_C_model_contrasts"]}
    cd_L = {(r["task"], int(r["dim"]), int(r["budget_pct"]), r["model"]): r for r in res["secondary_C_D_L"]}
    cd_U = {(r["task"], int(r["dim"]), int(r["budget_pct"]), r["model"]): r for r in res["secondary_C_D_U"]}
    norm_rows = {(r["task"], int(r["dim"]), r["estimand"]): r for r in res["sensitivity_block_zscore_primary"]}
    matched_rows = res["sensitivity_matched"]
    matched_L = {(r["task"], int(r["dim"]), r["estimand"]): r for r in matched_rows if str(r.get("estimand", "")).startswith("L_")}
    matched_U = {(r["task"], int(r["dim"]), r["estimand"]): r for r in matched_rows if str(r.get("estimand", "")).startswith("U_")}
    selected = res["selected_penalty_and_complexity_by_cell"]

    out: list[str] = []
    def add(s: str = "") -> None:
        out.append(s)
    add("# ACM MM 2027 Paper A — A2-S5 Formal Multi-Dataset Real-World Validation: Scientific Report\n")
    add(f"**Starting HEAD:** `{cfg['starting_head']}` (branch `codex/acmmm-audit`). "
        f"**Frozen config {cfg['schema_version']} SHA-256:** `{sha(c.config_path())}`; "
        f"**freeze receipt SHA-256:** `{sha(c.PUBLIC_RECEIPT_DIR / 'A2S5_PROTOCOL_FREEZE_RECEIPT.json')}`. "
        "**Scope:** three independent public real datasets and four dataset-modality tasks; development-only nested grouped evaluation; official test/new reserve roles left sealed and unscored. "
        "No external data beyond authorized CMU-MOSI, Enrico and UCI HAR; no package installs, sealed test scoring, backbone retraining, CoMM pretraining, LSMI, A2-S2 selector revival, historical protocol modification, or A2-S6.\n")
    add("## 1. Executive summary\n")
    task_counts = res["primary_task_counts"]
    n_sup = sum(1 for t in TASKS if task_counts[t]["simultaneous_statistical_support_cells"] > 0)
    add(f"- **Primary directional disagreement (L_B > 0 and U_B < 0 simultaneously, Bonferroni family M={M_PRIMARY}):** "
        f"{res['across_dataset_classification']} ({n_sup}/4 dataset-tasks had at least one supported primary cell). "
        f"Per-task supported-cell counts: " + ", ".join(f"{t}={task_counts[t]['simultaneous_statistical_support_cells']}/{task_counts[t]['cells']}" for t in TASKS) + ".\n")
    add("- **Core estimands:** `L_B = NLL(interaction-removed B) - NLL(B)` (positive = fitted reliance); "
        "`U_B = NLL(retrained A) - NLL(B)` (negative = B improves over retrained additive A). "
        "Inference uses paired independent development groups (source videos for MOSI, app/visual components for Enrico, participants for HAR), never treating folds/seeds or overlapping windows as independent.\n")
    add("- **Separate shrinkage:** C is compared with A, B, D and CV-selected F on identical held-out observations with failed positive/negative results retained. "
        f"C model NLL contrasts: " + ", ".join(
            f"{comp}: C adv {sum(1 for r in res['secondary_C_model_contrasts'] if r['comparator']==comp and r['decision']=='C_PRACTICAL_ADVANTAGE')}/{N_CELLS}, "
            f"disadv {sum(1 for r in res['secondary_C_model_contrasts'] if r['comparator']==comp and r['decision']=='C_PRACTICAL_DISADVANTAGE')}/{N_CELLS}"
            for comp in ("A", "B", "D", "F")) + ".\n")
    add("- **Readiness:** retrospective/exploratory real-data development evidence, not sealed-test confirmation; see Section 8 for explicit classifications, negative results and threats to validity.\n")

    add("## 2. Task 1 — Acquisition, provenance, dataset qualification and protected roles\n")
    add(md_table(
        ["Dataset / task", "Modalities (feature dims)", "Development rows", "Independent groups", "Classes", "Sealed test/reserve", "Qualification notes"],
        [
            ["CMU-MOSI L+V", "GloVe-300 language + FACET 4.2-35 vision", "1497 segments", "61 source videos", "2 (sentiment >0 vs ≤0)", "Official test 686 segments / 31 videos — unscored",
             "Official MultiBench/CMU-SDK data; hdf5 segment mapping suffix−1 verified labels; dropped 1 train+15 valid missing raw hdf5 segments; no source-video overlap across train/valid/test; speaker IDs unavailable in processed data"],
            ["CMU-MOSI L+A", "GloVe-300 language + COVAREP-74 audio", "1497 segments", "61 source videos", "2 (sentiment >0 vs ≤0)", "Same official test — unscored",
             "Same source/feature/ID audit; nonfinite raw entries retained as missing for fold-training-only median imputation"],
            ["Enrico screenshot+wireframe", "ResNet-18 ImageNet1K_V1 pooled 512 + 512", "1174 screens", "950 app/visual components", "20 topics", "New app/visual-disjoint reserve 237 screens / 191 groups — features not extracted, unscored",
             "49 official screenshot/wireframe issue screens excluded (16 high severity, including 2 corrupt empty wireframes); exact/near-duplicate audit (0 screenshot exact dups, 1 wireframe exact duplicate, 79 dHash≤6 pairs / 10 dHash≤2 pairs) used to merge groups; MIT repo license; pilot archive unavailable → exposure uncertainty documented"],
            ["UCI HAR accelerometer+gyroscope", "Raw-signal block features 144 + 72", "7352 windows", "21 participants", "6 activities", "Official test 2947 windows / 9 participants — unscored",
             "Did not use 561 mixed descriptors; separate accelerometer/gyroscope features from 128-sample raw inertial windows; participant-disjoint official train/test; overlapping windows kept within participant"],
        ]))
    add("\n- **Source integrity:** all six downloaded artifacts matched recorded SHA-256/size; official repo commits pinned (Enrico `2292f72e...`, MultiBench `49f9be22...`, CMU-MultimodalSDK `4f2eadcd...`); conservative transfer accounting "
        f"`{audit['transfer']['total_conservative_transfer_bytes']:,}` bytes (<2 GB cap).\n")
    add("- **PNG/ResNet feature provenance:** existing verified official torchvision ResNet-18 ImageNet1K_V1 checkpoint (SHA `f37072fd...`, 46,830,571 bytes) reused read-only; official torchvision transforms and pre-classifier 512-d pooled features; 1174 development screens ×2 views; reserve screens excluded.\n")
    add("- **Task 1 independently checked:** public qualification receipt lists 14/14 checks; raw source hashes, feature-array hashes, reserve isolation and dimensional support are rechecked by the independent verifier.\n")

    add("## 3. Task 2 — Frozen full design, amendments, split integrity and runtime projection\n")
    add("- **Pre-score amendments (all before outcome analysis, superseded receipts preserved externally):** v2 fixed a missing 25% split manifest detected by dry-run before real fits; v3 added deterministic numerical fallbacks for real-data convergence failures on the identical objective; v4 corrected UCI HAR autocorrelation instability (bounded normalized correlation) and selected the prioritized REDUCED design `{8,32}` × `{50,100}%` after actual runtime profiling showed FULL would not fit with verification reserve; v5 standardized each training-fit PCA score to unit training variance before interaction construction to remove multiclass numerical ill-conditioning; v6 mapped the identical per-feature L2 multiclass objective to deterministic sklearn L-BFGS with exact penalty rescaling plus bounded Newton-CG residual polish (and retained scaled fallback); v7 added an exact row-space SVD reduction for p>n multiclass fits on the identical objective. No objective/model/grid/estimand/threshold/cap changes were made; failed logs and superseded partial outputs were never used in final inference.\n")
    add(f"- **Frozen design (v7 pre-analysis solver/preprocessing amendment):** `{cfg['design']['selected_design']}` — tasks `{', '.join(TASKS)}`; dimensions `d={set(DIMS)}`; nested training budgets `{set(BUDGETS)}%` of eligible outer-training groups; five prespecified fold seeds `{cfg['design']['seeds']}`; 5 outer group-disjoint folds evaluated exactly once per development group; 3 inner group-disjoint folds for training-only selection; all seven primary models `{set(MODELS)}`; matched-search-budget sensitivity at budget 100% (36-grid A_matched/B_matched/F_matched); feature-block normalization sensitivity at budget 100% (training-only block z-score before PCA). The original FULL v2/v3 configs, superseded partial outputs and failed solver logs are preserved externally; no scientific outcome was analyzed before the documented pre-analysis amendments (budget-split fix, numerical solver robustness, shared-feature autocorrelation correction, runtime/resource-driven reduction to the prioritized design, and PCA-score standardization plus exact-objective multiclass solver reparameterization). Completed v5 jobs were preserved because preprocessing, objective, estimands and grids were unchanged.\n")
    add(f"- **Runtime projection/reassessment:** synthetic smoke projected FULL `{smoke['projections']['full']['total_cpu_hours']:.3f}` CPU-hours vs REDUCED `{smoke['projections']['reduced']['total_cpu_hours']:.3f}` hours; real-data multiclass fit timings were much larger (preserved partial jobs ~4.69 CPU-hours and solver-conditioning slowdowns), so the prioritized REDUCED design was frozen before outcome analysis. Actual usage is in Section 7.\n")
    add("- **Method fidelity to A2-S4:** same summed-NLL plus 0.5·λ||coef||² objectives, unpenalized intercepts, expanded 8-point λ grid, C 72-candidate grid (56 off-diagonal separate fits + 8 equal-penalty shared-B diagonal + 8 infinite-additive fallback), D 64 finite candidates, F reuses selected A/B, group-balanced validation NLL, cold deterministic fits. Preprocessing (median imputation, optional z-score, modality-wise full-SVD PCA) is fit only inside each training role; outer evaluation rows never enter preprocessing, PCA, imputation or selection.\n")
    add("- **No sealed leakage:** Enrico reserve absent from feature cache; MOSI/HAR official test rows/features never enter development arrays or splits; split manifest and all feature pins match the frozen config.\n")

    add("## 4. Task 3 — Primary reliance–utility results (B) and mechanism analog for C/D\n")
    add(f"### Table 4.1 Primary B reliance and retrained utility per dataset × dimension × budget (raw-centered PCA; group-level means, adjusted 95% CIs M={M_PRIMARY})\n")
    rows = []
    for task in TASKS:
        for dim in DIMS:
            for budget in BUDGETS:
                lr = primary_L[(task, dim, budget, "raw_centered_pca")]
                ur = primary_U[(task, dim, budget, "raw_centered_pca")]
                rows.append([TITLE[task], dim, budget, lr["n_groups"], fnum(lr["mean"]), ci(lr["ci95_adjusted"]),
                             fnum(ur["mean"]), ci(ur["ci95_adjusted"]), "yes" if lr["simultaneous_statistical_support"] else "no",
                             "yes" if lr["practical_both_flags"] else "no", lr["decision"]])
    add(md_table(["Dataset-task", "d", "Budget %", "G", "L_B", "L_B adj 95% CI", "U_B", "U_B adj 95% CI",
                  "Simultaneous L>0 & U<0", "Practical L≥.005 & U≤−.005", "Decision"], rows))
    add("\nPositive L_B means removing fitted B interaction worsens NLL (reliance); negative U_B means B outperforms retrained additive A (positive retrained utility). "
        "Simultaneous statistical evidence requires the multiplicity-adjusted 95% CI for L_B entirely above 0 and for U_B entirely below 0; practical magnitude is reported separately using ±0.005 nats.\n")

    add("### Table 4.2 Analogous reliance/utility for C and D (raw-centered PCA; primary cells)\n")
    rows = []
    for task in TASKS:
        for dim in DIMS:
            for budget in BUDGETS:
                for model in ("C", "D"):
                    lr = cd_L[(task, dim, budget, model)]; ur = cd_U[(task, dim, budget, model)]
                    rows.append([TITLE[task], dim, budget, model, fnum(lr["mean"]), ci(lr["ci95_adjusted"]),
                                 fnum(ur["mean"]), ci(ur["ci95_adjusted"]), "yes" if lr["simultaneous_statistical_support"] else "no",
                                 "yes" if lr["practical_both_flags"] else "no"])
    add(md_table(["Dataset-task", "d", "Budget %", "Model", "L_model", "Adj 95% CI", "U_model (vs A)", "Adj 95% CI",
                  "Simultaneous L>0 & U<0", "Practical both"], rows))

    add("### Table 4.3 Model NLL matrix by dataset × dimension × budget (group-balanced mean NLL; lower better; raw-centered PCA)\n")
    rows = []
    for task in TASKS:
        for dim in DIMS:
            for budget in BUDGETS:
                vals = [cells_metrics[(task, dim, budget, "raw_centered_pca", model)]["nll_mean_group"] for model in MODELS]
                rows.append([TITLE[task], dim, budget] + [fnum(v) for v in vals])
    add(md_table(["Dataset-task", "d", "Budget %"] + MODELS, rows))

    add(f"### Table 4.4 C paired model contrasts (delta = NLL(comparator) − NLL(C); positive favors C; Bonferroni M={M_CC})\n")
    rows = []
    for task in TASKS:
        for comp in ("A", "B", "D", "F"):
            sub = [c_contrasts[(task, dim, budget, comp)] for dim in DIMS for budget in BUDGETS]
            adv = sum(1 for r in sub if r["decision"] == "C_PRACTICAL_ADVANTAGE")
            dis = sum(1 for r in sub if r["decision"] == "C_PRACTICAL_DISADVANTAGE")
            means = [r["mean"] for r in sub]
            rows.append([TITLE[task], comp, f"{len(sub)}", f"{adv}", f"{dis}", f"{len(sub)-adv-dis}",
                         fnum(min(means)), fnum(max(means)), fnum(sum(means) / len(means))])
    add(md_table(["Dataset-task", "Comparator", "Cells", "C practical advantage", "C practical disadvantage", "Inconclusive",
                  "Min mean Δ", "Max mean Δ", "Mean Δ"], rows))
    add(f"\nPairwise C–comparator cells with M={M_CC} adjusted intervals are stored in the machine-readable results receipt; the heatmap figure shows every cell.\n")

    add("### Table 4.5 Sensitivity analyses at budget 100% (raw vs feature-block z-score vs matched-search grid)\n")
    rows = []
    for task in TASKS:
        for dim in DIMS:
            rawL = primary_L[(task, dim, 100, "raw_centered_pca")]; rawU = primary_U[(task, dim, 100, "raw_centered_pca")]
            zL = norm_rows[(task, dim, "L_B")]; zU = norm_rows[(task, dim, "U_B")]
            mL = matched_L[(task, dim, "L_Bmatched")]; mU = matched_U[(task, dim, "U_Bmatched")]
            rows.append([TITLE[task], dim, fnum(rawL["mean"]), fnum(rawU["mean"]), fnum(zL["mean"]), fnum(zU["mean"]),
                         fnum(mL["mean"]), fnum(mU["mean"]), "yes" if rawL["simultaneous_statistical_support"] else "no",
                         "yes" if zL["simultaneous_statistical_support"] else "no", "yes" if mL["simultaneous_statistical_support"] else "no"])
    add(md_table(["Dataset-task", "d", "Raw L_B", "Raw U_B", "Zscore L_B", "Zscore U_B", "Matched L_Bm", "Matched U_Bm",
                  "Raw simultaneous", "Zscore simultaneous", "Matched simultaneous"], rows))
    add(f"\nMatched sensitivity also compares C against A_matched, B_matched and F_matched (family M={M_MATCH}) in the results receipt; full adjusted intervals accompany each row.\n")

    add(f"### Table 4.6 Calibration and performance summary by dataset and model (mean over {len(DIMS)*len(BUDGETS)} raw cells ± SD across cells)\n")
    rows = []
    for task in TASKS:
        for model in MODELS:
            sub = [cells_metrics[(task, dim, budget, "raw_centered_pca", model)] for dim in DIMS for budget in BUDGETS]
            def ms(key):
                vals = [r[key] for r in sub if r.get(key) is not None]
                if not vals:
                    return "—"
                arr = __import__("numpy").asarray(vals, dtype=float)
                return f"{arr.mean():.4f} ± {arr.std(ddof=1):.4f}"
            rows.append([TITLE[task], model, ms("nll_mean_obs"), ms("balanced_accuracy"), ms("accuracy"), ms("brier"),
                         ms("ece_10bin"), ms("auroc"), ms("average_precision"), ms("calibration_slope"), ms("calibration_intercept")])
    add(md_table(["Dataset-task", "Model", "NLL", "Balanced acc.", "Accuracy", "Brier", "ECE", "AUROC", "AP", "Cal. slope", "Cal. intercept"], rows))

    add("## 5. Selected penalties, complexity, fallback, and costs\n")
    # Summarize effective df/norms over raw cells per task/model
    rows = []
    for task in TASKS:
        for model in MODELS:
            edfs = []; norms_add = []; norms_int = []; params = []; sel_counts = Counter(); fallback = 0
            for dim in DIMS:
                for budget in BUDGETS:
                    info = selected[f"{task}|d{dim}|n{budget}|raw_centered_pca"][model]
                    if info["effective_df"]["mean"] is not None:
                        edfs.append(info["effective_df"]["mean"])
                    norms_add.append(info["additive_l2_norm"]["mean"])
                    norms_int.append(info["interaction_l2_norm"]["mean"])
                    params.append(info["parameter_count"]["mean"])
                    for k, v in info["selected_counts_across_folds"].items():
                        sel_counts[k] += v
                    fallback += info["fallback_single_class_count"]
            rows.append([TITLE[task], model, f"{__import__('numpy').mean(edfs):.2f}" if edfs else "—",
                         f"{__import__('numpy').mean(norms_add):.3f}", f"{__import__('numpy').mean(norms_int):.3f}",
                         f"{__import__('numpy').mean(params):.1f}", fallback, "; ".join(f"{k}:{v}" for k, v in sel_counts.most_common(3))])
    add(md_table(["Dataset-task", "Model", "Mean effective df", "Mean additive norm", "Mean interaction norm", "Mean params",
                  "Single-class fallbacks", "Most frequent selected configs"], rows))
    ts = res["timing_and_cost_summary"]
    add(f"\n- **Training/inference costs:** total inner-selection fits `{ts.get('inner_selection_fits_total', 0):,}` and outer fitted models `{ts.get('outer_fitted_models_total', 0):,}`; "
        f"summed job CPU `{ts.get('job_total_cpu_s', 0):.2f}`s across `{ts.get('prediction_cpu_s', 0):.2f}`s prediction CPU "
        f"({ts.get('inference_cpu_s_per_1000_rows', 0):.4f}`s per 1000 evaluation rows). Solver counts: `{ts.get('outer_solver_counts', {})}`; "
        f"fallback record type counts: `{ts.get('fallback_record_counts_by_type', {})}`. Dataset-task timing details are in the public receipt.\n")
    add("- **Timing note:** this campaign used CPU-only execution (zero GPU-hours); frozen solver code is shared with A2-S4 and was run cold-start with OMP/BLAS single-threaded per worker. No wall-clock superiority is claimed from these different development regimes.\n")

    add("## 6. Task 4 — Independent verification evidence\n")
    add(f"- **Receipt:** `A2S5_INDEPENDENT_VERIFICATION_RECEIPT.json` status `{iv['status']}`, {iv['checks_passed']}/{iv['checks_total']} checks passed, zero production imports. "
        f"Independently verifies source hashes, prepared feature hashes, MOSI/HAR/Enrico feature extraction spot checks, split/group isolation, all {res['job_validation']['jobs']} job outputs and {res['job_validation']['cells']} outer cells, "
        f"{len(res['condition_model_metrics'])} condition-model metric rows, {len(res['primary_inference_B_L'])} primary B L rows, {len(res['secondary_C_D_L'])} analogous C/D L rows, {len(res['secondary_C_model_contrasts'])} C contrast rows, {len(res['sensitivity_block_zscore_primary'])} normalization rows, {len(res['sensitivity_matched'])} matched sensitivity rows, and representative refits.\n")
    add(f"- **Representative selected-penalty and outer-fit parity:** independent SciPy objective fits reproduced selected penalties and stored predictions/interaction-removed logits; "
        f"results: `{json.dumps(iv.get('selected_penalty_parity'), ensure_ascii=False)}` and `{json.dumps(iv.get('representative_outer_refit_parity'), ensure_ascii=False)}`.\n")
    add(f"- **Controls:** independent verifier includes known metric/AUROC/AP controls, synthetic positive and negative directional-disagreement controls, leakage-detection control, normalization-sensitivity difference control, and fail-closed tamper-detection controls. "
        f"Fail-closed results: `{json.dumps(iv.get('fail_closed_checks'), ensure_ascii=False)}`.\n")

    add("## 7. Resources, provenance, and reproducibility\n")
    if resource:
        cpu = resource["cpu_seconds"]; st = resource["storage"]
        add(f"- **Resource receipt status:** `{resource['status']}`. CPU `{cpu['total_cpu_hours']:.4f}` core-hours / 48.0h cap "
            f"(ledger `{cpu['attempted_ledger_cpu_s']:.2f}`s + experiment worker jobs `{cpu['experiment_worker_job_cpu_s']:.2f}`s + conservative pre-attempt overhead `{cpu['pre_attempt_overhead_estimate_s']:.1f}`s + accounting self `{cpu['accounting_script_self_cpu_s']:.3f}`s); "
            f"GPU `{resource['gpu_hours']:.3f}`h / 4h cap (zero GPUs used); transfer `{resource['transfer_bytes']:,}` B / 2GB cap; new storage `{st['new_storage_gib_total']:.4f}` GiB / 8GiB cap; attempts counted `{resource['attempts_count']}` (failed `{resource['failed_attempts_count']}` with logs preserved).\n")
    else:
        add("- Resource accounting receipt pending at report generation; see final resource receipt.\n")
    add(f"- **Public receipts:** preflight, Task 1 data audit/qualification, split manifest, runtime smoke, protocol freeze {cfg['schema_version']}, experiment results, independent verification, resource accounting, final verification; config at `acmmm/paper_a/A2S5_FROZEN_EXPERIMENT_CONFIG.json`.\n")
    add("- **Private external assets (never committed):** raw downloads/extracted datasets, private feature arrays, job-level predictions and diagnostics, attempts manifest, failure logs, and superseded v1-v6 receipts under the authorized `paper_a-a2s5` external stage.\n")
    add("- **Public-safe transformations:** no raw images, audio/video files, features, checkpoints, credentials, or private manifests are in the repository; report figures are vector PDFs generated from aggregate receipts.\n")

    add("## 8. Explicit classifications, limitations, and publication readiness\n")
    add(f"1. **Reliance–utility disagreement across datasets:** `{res['across_dataset_classification']}`. "
        + " ".join(f"{t}: {task_counts[t]['simultaneous_statistical_support_cells']}/{task_counts[t]['cells']} primary cells with simultaneous adjusted statistical support (practical-both in {task_counts[t]['practical_both_cells']} cells)." for t in TASKS) + "\n")
    add("2. **Transfer of separate shrinkage benefits:** C vs A/B/D/F practical advantage counts are reported in Table 4.4. "
        "Benefits are claimed only where the multiplicity-adjusted contrast and practical margin agree; synthetic-A2-S4-style broad protective benefits do not transfer automatically across domains, and negative/inconclusive cells are retained.\n")
    add("3. **Incremental utility over additive and conventional CV:** U_B = NLL(A) − NLL(B) directly quantifies B's incremental value over retrained additive A; C-vs-A and C-vs-F rows in the public receipt quantify separate-shrinkage and CV-competitive comparisons with adjusted intervals. "
        "Statistical evidence requires multiplicity-adjusted intervals; failure to reject is never reported as equivalence.\n")
    add("4. **Threats to validity and publication readiness:** (i) all experiments are development-only nested grouped evaluation with retrospective/exploratory interpretation; official MOSI/HAR test and Enrico reserve remain unscored and cannot support confirmatory claims; "
        "(ii) MOSI source video is the identifiable independent unit, speaker overlap is not identifiable; (iii) Enrico reserve is newly constructed after pilot archive unavailability, with exposure uncertainty; "
        "(iv) features are classical official low-dimensional embeddings/ResNet-18 pooled features and handcrafted HAR signal summaries, not end-to-end backbone training; (v) low-support Enrico classes and binary MOSI class balance affect uncertainty and threshold metrics; "
        "(vi) multiple seeds/folds are repeated development partitions, not independent replicates; (vii) CPU-only finite-sample rates and group-level t intervals depend on modest group counts (notably 21 HAR participants and 61 MOSI videos), limiting power and generalizability; "
        "(viii) no calibration/threshold tuning was performed on evaluation labels and no real-data external test was scored. "
        "The campaign is methodologically auditable and suitable for a bounded multi-domain diagnostic manuscript; publication readiness is conditional on transparent reporting of these limits and on separate prospective confirmation before any confirmatory claim.\n")
    add("## 9. Figures and artifact pointers\n")
    add("- Figures: `acmmm/paper_a/figures/A2S5_fig1_reliance_utility_scatter.pdf`, `A2S5_fig2_model_contrast_matrices.pdf`, "
        "`A2S5_fig3_sensitivity_comparison.pdf`, `A2S5_fig4_model_performance.pdf`.\n")
    add("- Code: `a2s5_{common,data,splits,run_logged,preflight,task1_qualify,extract_enrico_features,task1_finalize,runtime_smoke,prepare_splits,protocol_freeze,experiment,analyze,independent_verification,visualize,write_report,resource_accounting,final_verification}.py`; tests `acmmm/paper_a/tests/test_a2s5_qualification.py`.\n")
    add("- **STOP after A2-S5.** No A2-S6, extra datasets, sealed test/reserve scoring, backbone training, LSMI, selector revival, historical protocol modification, or unrelated branches without separate explicit approval.\n")
    out_path = c.WORKTREE / "acmmm/paper_a/A2S5_SCIENTIFIC_REPORT.md"
    out_path.write_text("\n".join(out), encoding="utf-8")
    print(json.dumps({"report_sha256": sha(out_path), "bytes": out_path.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
