"""Write the integrated A2-S6B scientific report from public receipts."""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s6b_common as c

TASKS = ["mosi_lv", "mosi_la", "enrico_sw", "har_ag"]
TITLES = {"mosi_lv": "CMU-MOSI L+V", "mosi_la": "CMU-MOSI L+A", "enrico_sw": "Enrico", "har_ag": "UCI HAR"}
ARCHS = ["U1", "U2", "ADD", "CONCAT", "LRTF", "MIF"]
FULL = ["ADD", "CONCAT", "LRTF", "MIF"]
INTER = ["CONCAT", "LRTF", "MIF"]
PROJ = ["D1", "D2", "D3", "D4"]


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
    pre = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6B_PREFLIGHT_RECEIPT.json")
    freeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6B_PROTOCOL_FREEZE_RECEIPT.json")
    controls = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6B_SYNTHETIC_CONTROLS_RECEIPT.json")
    train = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6B_ARCHITECTURE_TRAINING_RECEIPT.json")
    proj = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6B_PROJECTION_COMPUTATION_RECEIPT.json")
    stats = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6B_STATISTICAL_RESULTS_RECEIPT.json")
    iv = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6B_INDEPENDENT_VERIFICATION_RECEIPT.json")
    res_p = c.PUBLIC_RECEIPT_DIR / "A2S6B_RESOURCE_ACCOUNTING_RECEIPT.json"
    res = c.read_json(res_p) if res_p.is_file() else None
    cm = {(x["task"], x["dim"], x["arch"], x["condition"]): x for x in stats["condition_metrics"]}
    prim = {(x["task"], x["dim"], x["arch"], x["projection"], x["estimand"]): x for x in stats["primary_family_rows_d32"]}
    prim8 = {(x["task"], x["dim"], x["arch"], x["projection"], x["estimand"]): x for x in stats["sensitivity_d8"]["primary_rows"]}
    grows = {(x["task"], x["dim"], x["arch"], x["projection"]): x for x in stats["G_family_rows_d32"]}
    grows8 = {(x["task"], x["dim"], x["arch"], x["projection"]): x for x in stats["sensitivity_d8"]["G_rows"]}
    d4rows = {(x["task"], x["dim"], x["arch"], x["projection_second"]): x for x in stats["D4_gap_contrast_rows_d32"]}
    d4rows8 = {(x["task"], x["dim"], x["arch"], x["projection_second"]): x for x in stats["sensitivity_d8"]["D4_contrast_rows"]}
    cls = stats["primary_classification_d32"]

    out: list[str] = []
    def add(s: str = "") -> None:
        out.append(s)
    add("# ACM MM 2027 Paper A — A2-S6B Neural Architecture and Projection Generalization: Scientific Report\n")
    add(f"**Starting HEAD:** `{cfg['starting_head']}` (`{cfg['branch']}`). **Frozen experiment config SHA-256:** `{sha(c.config_path())}`. "
        f"**Protocol freeze receipt SHA-256:** `{sha(c.PUBLIC_RECEIPT_DIR / 'A2S6B_PROTOCOL_FREEZE_RECEIPT.json')}`. "
        "**Scope:** four frozen A2-S5 real development dataset-tasks (CMU-MOSI L+V and L+A, Enrico screenshot+wireframe, UCI HAR accelerometer+gyroscope; 5 grouped outer folds, budget 100%, d=32 primary and d=8 sensitivity, three independent initialization seeds per outer fold), development-only exploratory evaluation. "
        "No sealed test/reserve scoring, no new datasets, no backbone pretraining/retraining, no LSMI, no selector revival, no historical A2-S5/A2-S6A numerical changes, and no A2-S7.\n")

    add("## 1. Executive summary\n")
    add(f"- **Primary question 1 — simultaneous reliance–utility disagreement (L>0 and U<0):** d=32 classification: **{cls['architecture_survival_classification']}**; **{cls['dataset_transfer_classification']}**; **{cls['projection_survival_classification']}**. "
        f"Supported primary cells: {len(cls['supported_cells'])}/48 (architecture×projection×task); practical-both cells: {len(cls['practical_both_cells'])}/48. "
        "L = NLL(projection P of frozen predictor f) − NLL(f); U = NLL(retrained additive MLP ADD) − NLL(f). With `U < 0` meaning retrained additive ADD has lower NLL than frozen neural predictor f, simultaneous L>0 and `U < 0` is positive fitted reliance plus negative incremental utility of f relative to additive retraining.\n")
    add(f"- **Primary question 2 — positive projection-retraining gap G = L − U = NLL(P f) − NLL(ADD):** direct paired group inference (M=48): practical positive G in {len(cls['G_positive_cells'])}/48 cells; practical negative G in {len(cls['G_negative_cells'])}/48 cells; remaining inconclusive. G identity max absolute numerical error across all group vectors is `{stats['G_identity_max_abs_error']:.3e}`.\n")
    add(f"- **Primary question 3 — does D4 nonlinear additive projection reduce the gap relative to D1/D3?** M=24 contrasts (per arch×task): versus D1: {cls['D4_contrast_counts']['D1']}; versus D3: {cls['D4_contrast_counts']['D3']}. Negative contrast means D4 has lower NLL than the comparator projection and reduces the projection gap.\n")
    add("- **Primary question 4 — architecture/dataset/projection dependence:** full per-cell matrices below expose dependence across CONCAT, LRTF, MIF; across four dataset-tasks; and across D1 official evaluation-reference EMAP, D2 training-reference EMAP, D3 linear additive LS, and D4 nonlinear additive distillation. Negative/inconclusive cells are retained; failure to reject is not equivalence. All diagnostics are exploratory development-only extensions.\n")

    add("## 2. Task 1 — Data, frozen representations, architectures, and capacity matching\n")
    rows_ds = []
    for task in TASKS:
        d = cfg["datasets"][task]
        rows_ds.append([TITLES[task], ", ".join(d["modalities"]), d["development_rows"], d["development_groups"], d["K"], d["sealed_official_test"] if "sealed_official_test" in d else d["sealed_reserve"]])
    add(md_table(["Dataset-task", "Modalities", "Development rows", "Independent groups", "K", "Sealed role (unscored)"], rows_ds))
    add("\n- **Frozen representations and splits:** identical to A2-S5 raw-centered PCA representations, training-only median imputation/full-SVD PCA/(unique score standardization to unit training variance), five group-disjoint outer folds and three group-disjoint inner folds at budget 100%; outer evaluation rows never enter imputation, PCA, standardization, hyperparameter/early-stopping selection, D3 fitting, or D4 fitting.\n")
    rows_arch = []
    for key, spec in cfg["architectures"]["architecture_specs"].items():
        rows_arch.append([key, spec["target_params_ADD"]] + [f"{spec['widths'][a]['params']} ({100*spec['relative_param_deviation'][a]:+.2f}%)" for a in ARCHS])
    add(md_table(["Cell", "ADD target params", "U1", "U2", "ADD", "CONCAT", "LRTF", "MIF"], rows_arch))
    add(f"\n- **Capacity match:** all architectures are within 10% of the frozen ADD target budget; maximum absolute deviation is {100*cfg['architectures']['max_relative_param_deviation']:.2f}% (MIF d=32/K=6 discrete output-dimension limitation, reported). ADD uses two modality MLPs of hidden width 30; U1/U2 are capacity-matched unimodal MLPs; CONCAT is capacity-matched; LRTF/MIF wrap official MultiBench fusion classes plus linear K-logit heads.\n")
    add("- **Official low-rank tensor fusion (LRTF):** official `LowRankTensorFusion` from MultiBench commit `49f9be224f342de005b7f001281f33df4301eb22` (`fusions/common_fusions.py` SHA `f2ac6316...`) computes low-rank fused features; adaptation wraps value-identical official tensor attributes (`fusion_weights`, `fusion_bias`, and factor list) as registered nn.Parameters on the same official module (PyTorch 2.x otherwise leaves them unregistered, and on CUDA converts Parameters to plain Tensors via `.to(cuda:0)`), then appends a linear head. Forward math is unchanged; parity with unmodified official class with identical parameters is exact (`max_abs_diff=0.0`).\n")
    add("- **Official multiplicative-interaction fusion (MIF):** official `MultiplicativeInteractions2Modal(output='matrix')` from the same pinned MultiBench file, wrapped with a linear K-logit head; parity with unmodified official module is exact (`max_abs_diff=0.0`).\n")
    add("- **Synthetic controls (no real outcomes):** " + f"status `{controls['status']}` ({controls['checks_passed']}/{controls['checks_total']} checks). " +
        "Additive synthetic labels learned by ADD/CONCAT; XOR learned by interaction architectures while ADD remains at chance; convergence finite/decreasing; initialization-seed variation reported; preprocessing training features invariant to evaluation outliers; frozen splits group-isolated. XOR accuracy means: " +
        "; ".join(f"{a}={v['accuracy_mean']:.3f}" for a, v in controls["xor_by_arch"].items()) + ".\n")

    add("## 3. Task 2 — Frozen neural projections and logit gauge\n")
    add("All models output K logits centered to zero class mean per sample (consistent gauge; for binary K=2 centered two-logit vectors are softmax-equivalent to scalar logistic logits).\n")
    add("- **D1 official evaluation-reference product-marginal EMAP:** `P_D1 f(z1_i,z2_i) = mean_j f(z1_i,Z2_eval_j) + mean_k f(Z1_eval_k,z2_i) − double_mean f(Z1_eval,Z2_eval)`. Computed by exact exhaustive chunked pair averaging over all evaluation marginals (max 131072 pair rows per forward chunk); no sampling or approximation. Official Hessel–Lee `emap.py` (commit `b14bed3d...`, SHA `7596430f...`) parity on arbitrary logits and exhaustive bilinear/algebra identities verified in prior/independent controls.\n")
    add("- **D2 training-reference product-marginal EMAP:** identical product-marginal formula using all outer-training observations as reference marginals, evaluated on outer-evaluation inputs; exact chunked exhaustive pair averaging (no sampling/approximation). This is distinct from D1 because training and evaluation feature marginals differ; for general nonlinear neural functions it is not algebraically identical to coefficient deletion.\n")
    add("- **D3 joint-distribution linear additive logit projection:** ordinary least squares on `[1,Z1,Z2]` to frozen centered teacher logits using all outer-training observations only; exact linear algebra; no evaluation labels/rows.\n")
    add("- **D4 joint-distribution nonlinear additive logit projection:** additive architecture class identical to retrained ADD (two modality MLPs width 30, ReLU, summed logits), fit by MSE to frozen centered teacher logits on outer-training observations only using the same 4-configuration × 3-inner-fold grid and early stopping on group-balanced validation MSE to teacher logits. No labels used in D4 fitting/selection; D4 is logit distillation, distinct from supervised additive retraining (ADD).\n")
    add("- **Exactness and scope:** projections are restricted additive/product-marginal projections of frozen neural functions, not unrestricted functional ANOVA decompositions (Lengerich et al., AISTATS 2020). D4 gap reduction asks whether a nonlinear additive distillation approaches supervised additive retraining, not whether it recovers unrestricted main effects.\n")

    add("## 4. Training, optimization, initialization, and validation access\n")
    add(f"- Frozen optimizer/search: full-batch AdamW; shared grid of 4 `(learning_rate, weight_decay)` configurations `{cfg['training']['hp_grid']}`; max {cfg['training']['max_epochs']} epochs; early-stop patience {cfg['training']['early_stop_patience']} on group-balanced inner-validation NLL; inner selection seed {cfg['training']['inner_selection_seed']}; selected configuration minimizes mean inner-fold best validation NLL; selected outer epochs = rounded mean inner-fold best epoch (>=1); outer refits from scratch at three independent initialization seeds {cfg['design']['init_seeds']} with the same preprocessing/search budget for every architecture and fold.\n")
    add("- Inner selection fits preprocessing on inner-training groups only and validates on held-out inner-validation groups; outer refit fits preprocessing on all budget100 outer-training groups; outer evaluation labels are never used for early stopping/selection; no evaluation rows enter training. Seeds are initialization indices, not independent replicates; group-level losses average the three initialization seeds within each independent development group before paired inference.\n")
    add(f"- Training receipt: `{train['status']}` ({train['selection_cases']} selection cases, {train['outer_model_cases']} outer model cases; private model count {train['private_model_count']}; all finite training losses). Projection computation receipt: `{proj['status']}` ({proj['cases']} / {proj['expected_cases']} teacher-projection cases; {proj['d4_models']} D4 models; exact EMAP pair forwards total {proj['emap_pair_forwards_total']:,}; max abs teacher logit parity {proj['max_abs_teacher_logit_parity']:.3e}).\n")

    add("## 5. Task 3 — Architecture performance, reliance, utility, projection gaps, and classification\n")
    rows_full = []
    for task in TASKS:
        for arch in ARCHS:
            cmr = cm[(task, 32, arch, "FULL")]
            rows_full.append([TITLES[task], arch, cmr["param_count"], fnum(cmr["nll_mean_group"]), f"{cmr['nll_mean_group_seed_sd']:.4f}",
                              fnum(cmr["nll_mean_obs"]), fnum(cmr["accuracy"]), fnum(cmr["balanced_accuracy"]),
                              fnum(cmr["brier"]), fnum(cmr["ece_10bin"]),
                              fnum(cmr["auroc"]) if cmr.get("auroc") is not None else (fnum(cmr.get("auroc_ovr_macro")) if cmr.get("auroc_ovr_macro") is not None else "—"),
                              fnum(cmr["average_precision"]) if cmr.get("average_precision") is not None else (fnum(cmr.get("average_precision_ovr_macro")) if cmr.get("average_precision_ovr_macro") is not None else "—")])
    add("### Table 5.1 Full predictor performance at d=32, budget 100% (group-balanced NLL mean and seed SD; pooled OOF metrics averaged over 3 seeds)\n")
    add(md_table(["Task", "Arch", "Params", "Group NLL", "Seed SD", "Obs NLL", "Acc", "Bal acc", "Brier", "ECE10", "AUROC/OVR", "AP/OVR"], rows_full))
    add("\n### Table 5.2 Primary simultaneous directional-disagreement matrix (d=32, M=96 Bonferroni adjusted 95% CIs)\n")
    rows_prim = []
    for task in TASKS:
        for arch in INTER:
            for P in PROJ:
                lr = prim[(task, 32, arch, P, f"L_{arch}_{P}")]; ur = prim[(task, 32, arch, P, "U")]
                gr = grows[(task, 32, arch, P)]
                rows_prim.append([TITLES[task], arch, P, fnum(lr["mean"]), ci(lr["ci95_adjusted"]), fnum(ur["mean"]), ci(ur["ci95_adjusted"]),
                                  "yes" if lr["simultaneous_statistical_support"] else "no", "yes" if lr["practical_both_flags"] else "no",
                                  lr["decision"], fnum(gr["mean"]), ci(gr["ci95_adjusted"]), gr["decision"]])
    add(md_table(["Task", "Arch f", "P", "L", "L adj 95% CI", "U", "U adj 95% CI", "Simultaneous L>0 & U<0", "Practical both L≥.005 & U≤−.005", "Directional decision", "G", "G adj 95% CI (M=48)", "G decision"], rows_prim))
    add("\nL = NLL(P f) − NLL(f); U = NLL(ADD_retrained) − NLL(f); G = NLL(P f) − NLL(ADD_retrained) = L − U. Negative U means retrained additive ADD performs better than f. Positive L means the projection worsens NLL relative to f. Positive G is a positive projection–retraining gap (retrained additive better than projection); negative G means the projection is better than retrained additive.\n")
    add("### Table 5.3 G projection-gap summary counts\n")
    g_counts = {}
    for arch in INTER:
        for P in PROJ:
            ds = [grows[(t, 32, arch, P)]["decision"] for t in TASKS]
            g_counts[(arch, P)] = collections.Counter(ds)
    rows_gsum = []
    for arch in INTER:
        for P in PROJ:
            gs = g_counts[(arch, P)]
            rows_gsum.append([arch, P, sum(1 for x in stats["G_family_rows_d32"] if x["arch"] == arch and x["projection"] == P and x["decision"] == "PRACTICAL_PROJECTION_GAP_POSITIVE"),
                              sum(1 for x in stats["G_family_rows_d32"] if x["arch"] == arch and x["projection"] == P and x["decision"] == "PRACTICAL_PROJECTION_GAP_NEGATIVE"),
                              sum(1 for x in stats["G_family_rows_d32"] if x["arch"] == arch and x["projection"] == P and x["decision"] == "INCONCLUSIVE")])
    add(md_table(["Arch", "Projection", "Practically positive G (of 4 tasks)", "Practically negative G", "Inconclusive"], rows_gsum))
    add("\n### Table 5.4 D4 nonlinear additive projection gap contrasts (d=32, M=24 adjusted 95% CIs)\n")
    rows_d4 = []
    for task in TASKS:
        for arch in INTER:
            for P in ("D1", "D3"):
                rr = d4rows[(task, 32, arch, P)]
                rows_d4.append([TITLES[task], arch, f"D4−{P}", fnum(rr["mean"]), ci(rr["ci95_adjusted"]), rr["decision"]])
    add(md_table(["Task", "Arch", "Contrast", "Mean ΔG", "Adj 95% CI", "Decision"], rows_d4))
    add("\nNegative contrast means D4 has lower NLL than the comparator projection (reduces projection–retraining gap); positive means D4 is worse; 0/inconclusive retained.\n")
    add("### Table 5.5 Primary classification by architecture, task, and projection (d=32)\n")
    rows_cls = []
    for arch, v in cls["by_architecture"].items():
        rows_cls.append(["Architecture", arch, f"{v['supported_cells']}/{v['cells']}", ",".join(v["tasks_supported"]) or "none", ",".join(v["projections_supported"]) or "none"])
    for task, v in cls["by_task"].items():
        rows_cls.append(["Task", TITLES[task], f"{v['supported_cells']}/{v['cells']} (practical {v['practical_both_cells']})", ",".join(v["architectures_supported"]) or "none", ",".join(v["projections_supported"]) or "none"])
    for P, v in cls["by_projection"].items():
        rows_cls.append(["Projection", P, f"{v['supported_cells']}/{v['cells']}", ",".join(v["tasks_supported"]) or "none", ",".join(v["architectures_supported"]) or "none"])
    add(md_table(["Grouping", "Name", "Supported cells", "Tasks supported", "Architectures/projections supported"], rows_cls))
    add(f"\n**Architecture-survival label:** `{cls['architecture_survival_classification']}`; **dataset-transfer label:** `{cls['dataset_transfer_classification']}`; **projection-survival label:** `{cls['projection_survival_classification']}`.\n")

    add("## 6. Sensitivity analysis d=8 (exploratory, not primary)\n")
    c8 = stats["sensitivity_d8"]["classification"]
    add(f"- d=8 classifications: architecture **{c8['architecture_survival_classification']}**, dataset **{c8['dataset_transfer_classification']}**, projection **{c8['projection_survival_classification']}**; supported cells {len(c8['supported_cells'])}/48; G practical-positive cells {len(c8['G_positive_cells'])}/48; D4 contrast counts vs D1: {c8['D4_contrast_counts']['D1']}; vs D3: {c8['D4_contrast_counts']['D3']}.\n")
    rows_p8 = []
    for task in TASKS:
        for arch in INTER:
            for P in PROJ:
                lr = prim8[(task, 8, arch, P, f"L_{arch}_{P}")]; ur = prim8[(task, 8, arch, P, "U")]
                rows_p8.append([TITLES[task], arch, P, fnum(lr["mean"]), ci(lr["ci95_adjusted"]), fnum(ur["mean"]), ci(ur["ci95_adjusted"]),
                                "yes" if lr["simultaneous_statistical_support"] else "no", "yes" if lr["practical_both_flags"] else "no"])
    add(md_table(["Task", "Arch", "P", "L", "L adj 95% CI", "U", "U adj 95% CI", "Simultaneous", "Practical both"], rows_p8))

    add("\n## 7. Projection reconstruction error, cross-pair support, and training-only modality dependence\n")
    rec_map = {}
    for row in stats["projection_reconstruction_rows"]:
        rec_map[(row["task"], row["dim"], row["arch"], row["projection"])] = row
    rows_rec = []
    for task in TASKS:
        for arch in FULL:
            for P in PROJ:
                if (task, 32, arch, P) in rec_map:
                    rr = rec_map[(task, 32, arch, P)]
                    rows_rec.append([TITLES[task], arch, P, fnum(rr["rms_mean"], 5), fnum(rr["max_abs_mean"], 5), fnum(rr["relative_rms_mean"], 4)])
    add("### Table 7.1 Evaluation-set projection reconstruction error at d=32 (RMS and max-abs logit error vs frozen teacher)\n")
    add(md_table(["Task", "Arch", "Projection", "RMS logit error", "Mean max-abs logit error", "Relative RMS"], rows_rec))
    cross_map = {(r["task"], r["dim"], r["arch"], r["condition"]): r for r in stats["cross_pair_support_rows"]}
    rows_cross = []
    for task in TASKS:
        for arch in FULL:
            for cond in ["FULL", "D1", "D2", "D3", "D4"]:
                cr = cross_map.get((task, 32, arch, cond))
                if cr:
                    rows_cross.append([TITLES[task], arch, cond, fnum(cr["observed_nll_group_mean"]), fnum(cr["crossed_nll_group_mean"]),
                                       fnum(cr["crossed_minus_observed_nll_mean"]), fnum(cr["observed_balanced_accuracy_mean"]),
                                       fnum(cr["crossed_balanced_accuracy_mean"])])
    add("\n### Table 7.2 Descriptive observed versus crossed evaluation-pair support at d=32 (cyclic half-roll permutation within evaluation fold; crossed minus observed NLL)\n")
    add(md_table(["Task", "Arch", "Condition", "Observed group NLL", "Crossed group NLL", "Crossed−Observed NLL", "Observed bal acc", "Crossed bal acc"], rows_cross))
    add("\nThese are descriptive pairing diagnostics, not causal claims; positive crossed-minus-observed NLL indicates predictions degrade under mismatched modality pairing, but does not establish a mechanism.\n")
    rows_cca = []
    for rr in stats["training_modality_dependence_rows"]:
        rows_cca.append([TITLES[rr["task"]], rr["dim"], fnum(rr["top_canonical_correlation_mean"]), fnum(rr["top_canonical_correlation_sd"]),
                         fnum(rr["mean_squared_canonical_correlation_mean"]), fnum(rr["mean_squared_canonical_correlation_sd"])])
    add("### Table 7.3 Training-only modality dependence (canonical correlations on outer-training standardized PCA scores, no evaluation data)\n")
    add(md_table(["Task", "d", "Top canonical corr mean", "SD", "Mean squared canonical corr", "SD"], rows_cca))
    add("\n### Table 7.4 Initialization-seed variation (mean seed SD of group-balanced NLL across cells, descriptive)\n")
    rows_sv = [[x["arch"], x["condition"], x["cells"], fnum(x["mean_seed_nll_group_sd"], 5), fnum(x["max_seed_nll_group_sd"], 5)] for x in stats["seed_variation_summary"]]
    add(md_table(["Arch", "Condition", "Cells", "Mean seed NLL SD", "Max seed NLL SD"], rows_sv))

    add("\n## 8. Historical A2-S5 A/B/C references\n")
    rows_h = []
    for r in stats["historical_A2S5_reference_rows"]:
        rows_h.append([TITLES[r["task"]], r["dim"], r["model"], fnum(r["nll_mean_group"]), fnum(r["nll_mean_obs"]),
                       fnum(r["accuracy"]), fnum(r["balanced_accuracy"]), fnum(r["brier"]), fnum(r["ece_10bin"])])
    add("These are frozen A2-S5 linear-logistic references at budget100 raw-centered PCA (deterministic per-fold selected models; no neural initialization seeds). Historical A2-S5 numerical files and A2-S6A sign erratum remain unchanged; no A2-S5 numbers were re-run or altered.\n")
    add(md_table(["Task", "d", "A2-S5 model", "Group NLL", "Obs NLL", "Acc", "Bal acc", "Brier", "ECE10"], rows_h))

    add("\n## 9. Verification, controls, and resources\n")
    add(f"- **Independent verifier:** `A2S6B_INDEPENDENT_VERIFICATION_RECEIPT.json` status `{iv['status']}`, {iv['checks_passed']}/{iv['checks_total']} checks, zero production imports, exact replay of all 720 supervised model files, 480 projection cases, 480 D4 models, 8 task×dim cells, 22 conditions, splits/group isolation, all primary/G/D4 inference rows, G identity, representative projection parity, representative supervised and D4 independent CPU refits, positive/negative directional controls, official EMAP logits parity, and fail-closed tamper/leakage controls.\n")
    add(f"- **Synthetic controls receipt:** `{controls['status']}` ({controls['checks_passed']}/{controls['checks_total']} checks), including official MultiBench LRTF/MIF forward parity (exact 0.0 with value-identical parameters), official EMAP arbitrary-logit parity, exact chunked EMAP parity against brute product, additive/XOR learning, convergence, initialization variation, evaluation-outlier invariance, and split isolation.\n")
    if res:
        add(f"- **Resource accounting:** `{res['status']}`. CPU core-hours `{res['cpu_core_hours']['total_cpu_core_hours']:.4f}` / 24.0 (conservative allocated cores × wall + accounting self), GPU-hours `{res['gpu_hours']:.4f}` / 12.0 (conservative wall × allocated GPUs, including queue/launch wait), max GPUs per attempt {res['max_gpus_per_attempt']} / 2, official-source transfer bytes `{res['transfer_bytes']:,}` / 200,000,000, new storage `{res['storage']['new_storage_gib_total']:.4f}` GiB / 4 GiB, attempts {res['attempts_count']} (failed {res['failed_attempts_count']}, logs preserved). Private failed/partial attempts, superseded freeze receipts, and failed GPU/smoke attempts are preserved externally.\n")
    else:
        add("- Resource accounting receipt pending at report generation; final resource receipt supersedes this line.\n")
    add("- **Public-safe files:** frozen config, scripts `a2s6b_*.py`, vendored exact official MultiBench fusion file with pin hash, tests `test_a2s6b_qualification.py`, public receipts `A2S6B_*.json`, report, and vector PDF figures. External stage `acmmm-data/paper_a-a2s6b/` contains frozen prepared features/splits from prior stages, private model weights, private projection cases, private logs, failed logs, superseded freeze receipts and attempts ledger; never committed.\n")

    add("## 10. Limitations and interpretation\n")
    add("- **Development-only exploratory scope:** all four dataset-tasks are real development splits; official MOSI/HAR test sets and Enrico reserve remain sealed and unscored. No confirmatory/held-out test claim is made. Neural architectures use frozen classical PCA representations (MOSI embeddings, Enrico ResNet-18 pooled features, HAR raw-signal summaries) and are not end-to-end pretrained backbones; no backbone retraining/pretraining occurred.\n")
    add("- **Modest independent units:** MOSI 61 source videos, Enrico 950 app/visual components, HAR 21 participants. HAR has only 21 independent groups and wide adjusted intervals; MOSI binary class balance and Enrico multiclass low-support variability limit precision. Repeated initialization seeds and folds are not independent replicates; analyses average seeds within groups before paired inference.\n")
    add("- **Projection definitions are restricted:** D1/D2 are product-marginal EMAP projections under evaluation/training-reference marginals; D3 is linear additive LS; D4 is nonlinear additive distillation in the ADD architecture class. None is unrestricted functional ANOVA; D4 is not supervised retraining and uses no labels. D1/D2 exact chunked computations are exhaustive (no sampling approximation).\n")
    add("- **Gap identity and inference:** G is directly tested with paired group-level intervals rather than subtracting separate CIs; G=L−U is verified numerically. Failure to reject is not equivalence; negative and inconclusive cells are reported. D4 gap contrasts are specific to the prespecified D1/D3 comparators; D2 D4 contrasts are not part of the multiplicity-controlled primary family.\n")
    add("- **Descriptive diagnostics:** training-only canonical correlations summarize linear modality dependence; crossed-pair support uses deterministic cyclic mismatching and is descriptive, not causal. Initialization seed SD describes optimization variability, not independent evidence.\n")
    add("- **STOP boundary:** **STOP after A2-S6B.** No A2-S7, sealed evaluation, new datasets, backbone pretraining/retraining, LSMI, selector revival, or historical modification without separate explicit approval.\n")

    path = c.WORKTREE / "acmmm/paper_a/A2S6B_SCIENTIFIC_REPORT.md"; path.write_text("\n".join(out), encoding="utf-8")
    print(json.dumps({"report_sha256": sha(path), "bytes": path.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
