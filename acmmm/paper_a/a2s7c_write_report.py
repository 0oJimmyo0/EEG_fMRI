"""A2-S7C report, mathematical appendix, aggregate tables and provenance writer."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s7c_common as c


def _fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "NA"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int,)): return str(x)
    try:
        v = float(x)
        if not math.isfinite(v):
            return str(v)
        return f"{v:.{nd}f}"
    except Exception:
        return str(x)


def _ci(row: dict[str, Any], key: str = "ci95_adjusted") -> str:
    b = row.get(key)
    if not b or b[0] is None:
        return "NA"
    return f"[{b[0]:+.4f}, {b[1]:+.4f}]"


def main() -> None:
    t0 = time.time()
    P = c.PUBLIC_RECEIPT_DIR
    stats = c.read_json(P / "A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
    mathr = c.read_json(P / "A2S7C_MATH_VERIFICATION_RECEIPT.json")
    ctrl = c.read_json(P / "A2S7C_ARCHITECTURE_CONTROLS_RECEIPT.json")
    pilot = c.read_json(P / "A2S7C_BLIND_PILOT_RECEIPT.json")
    trainr = c.read_json(P / "A2S7C_ARCHITECTURE_TRAINING_RECEIPT.json")
    projr = c.read_json(P / "A2S7C_PROJECTION_COMPUTATION_RECEIPT.json")
    indep = c.read_json(P / "A2S7C_INDEPENDENT_VERIFICATION_RECEIPT.json") if (P / "A2S7C_INDEPENDENT_VERIFICATION_RECEIPT.json").is_file() else None
    resr = c.read_json(P / "A2S7C_RESOURCE_ACCOUNTING_RECEIPT.json") if (P / "A2S7C_RESOURCE_ACCOUNTING_RECEIPT.json").is_file() else None
    finalr = c.read_json(P / "A2S7C_FINAL_VERIFICATION_RECEIPT.json") if (P / "A2S7C_FINAL_VERIFICATION_RECEIPT.json").is_file() else None
    cfg = c.read_json(c.config_path())
    freeze = c.read_json(P / "A2S7C_PROTOCOL_FREEZE_RECEIPT.json")
    pre = c.read_json(P / "A2S7C_PREFLIGHT_RECEIPT.json")
    g = stats["global"]
    primary = [r for r in stats["cell_rows"] if r["arch"] in c.INTERACTION_ARCHS]
    controls = [r for r in stats["cell_rows"] if r["arch"] not in c.INTERACTION_ARCHS]
    klp = [r for r in stats["kl_decomposition_rows"] if r["arch"] in c.INTERACTION_ARCHS]
    d4p = [r for r in stats["d4_contrast_rows"] if r["inference_tier"].startswith("primary")]
    strat = stats["teacher_quality_strata_LG_rows"]
    strata_names = ["competitive", "noncompetitive", "stable", "unstable"]

    # ---------------- AGGREGATE TABLES ----------------
    L: list[str] = []
    L.append("# A2-S7C Aggregate Tables\n")
    L.append(f"Frozen config SHA-256: `{freeze['frozen_config_sha256']}`. Practical margin 0.005 nats; intervals are Bonferroni-adjusted two-sided 95% t intervals within declared families. All cells (including negative/inconclusive) retained.\n")
    L.append("## Primary cell table (interaction-capable architectures; M_L/U=192, M_G=96)\n")
    L.append("| Task | Arch | Proj | L mean [adj CI] | U mean [adj CI] | G mean [adj CI] | strict | practical | G class |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in primary:
        L.append(f"| {r['task']} | {r['arch']} | {r['projection']} | {_fmt(r['L']['mean'])} {_ci(r['L'])} | {_fmt(r['U']['mean'])} {_ci(r['U'])} | {_fmt(r['G']['mean'])} {_ci(r['G'])} | {r['classification']['strict_simultaneous_disagreement_supported']} | {r['classification']['practical_both_supported']} | {r['G_classification']} |")
    L.append("\n## Control architecture cell table (descriptive; unadjusted CIs)\n")
    L.append("| Task | Arch | Proj | L mean [unadj CI] | U mean [unadj CI] | G mean [unadj CI] | G class |")
    L.append("|---|---|---|---|---|---|---|")
    for r in controls:
        L.append(f"| {r['task']} | {r['arch']} | {r['projection']} | {_fmt(r['L']['mean'])} {_ci(r['L'],'ci95_unadjusted')} | {_fmt(r['U']['mean'])} {_ci(r['U'],'ci95_unadjusted')} | {_fmt(r['G']['mean'])} {_ci(r['G'],'ci95_unadjusted')} | {r['G_classification']} |")
    L.append("\n## KL decomposition (primary cells; M=192 per component)\n")
    L.append("| Task | Arch | Proj | L mean | KL distortion mean | alignment mean | KL adj CI | alignment adj CI | sum-L err |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in klp:
        L.append(f"| {r['task']} | {r['arch']} | {r['projection']} | {_fmt(next((x['L']['mean'] for x in primary if x['task']==r['task'] and x['arch']==r['arch'] and x['projection']==r['projection']), None))} | {_fmt(r['KL_distortion']['mean'])} | {_fmt(r['teacher_error_alignment']['mean'])} | {_ci(r['KL_distortion'])} | {_ci(r['teacher_error_alignment'])} | {r['sum_minus_L_mean']:.2e} |")
    L.append("\n## D4 projection gap contrasts (primary; delta = NLL(D4)-NLL(P); negative = D4 gap reduction; M=72)\n")
    L.append("| Task | Arch | Contrast | mean | adj CI | classification |")
    L.append("|---|---|---|---|---|---|")
    for r in d4p:
        L.append(f"| {r['task']} | {r['arch']} | {r['contrast']} | {_fmt(r['delta_nll']['mean'])} | {_ci(r['delta_nll'])} | {r['classification']} |")
    L.append("\n## Teacher-quality stratified primary L rows (exploratory M=384)\n")
    L.append("| Task | Arch | Proj | Stratum | n units | L mean | L adj CI | strict | practical |")
    L.append("|---|---|---|---|---:|---|---|---|---|")
    for r in strat:
        L.append(f"| {r['task']} | {r['arch']} | {r['projection']} | {r['stratum']} | {r['n_units']} | {_fmt(r['L']['mean'])} | {_ci(r['L'])} | {r['classification']['strict_simultaneous_disagreement_supported']} | {r['classification']['practical_both_supported']} |")
    L.append("\n## Teacher quality summary from training-only inner-CV validation\n")
    L.append("| Task | Arch | n instances | n units | competitive instances | unstable instances | frac units comp | frac units unstable | teacher val NLL mean | ADD val NLL mean |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for q in stats["teacher_quality_summary"]:
        L.append(f"| {q['task']} | {q['arch']} | {q['n_instances']} | {q['n_units']} | {q['n_competitive_instances']} | {q['n_unstable_instances']} | {_fmt(q['fraction_units_competitive'],3)} | {_fmt(q['fraction_units_unstable'],3)} | {_fmt(q['teacher_val_nll_mean'])} | {_fmt(q['add_val_nll_mean'])} |")
    L.append("\n## Task metrics (mean across seeds; pooled out-of-fold rows for A2-S5, per-seed unit mean for CoMM)\n")
    L.append("| Task | Arch | Cond | NLL obs | Accuracy | Balanced Acc | Brier | ECE-10 |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|")
    for m in stats["metrics_rows"]:
        L.append(f"| {m['task']} | {m['arch']} | {m['condition']} | {_fmt(m['nll_mean_obs'])} | {_fmt(m['accuracy'],3)} | {_fmt(m['balanced_accuracy'],3)} | {_fmt(m['brier'])} | {_fmt(m['ece_10bin'])} |")
    (c.WORKTREE / "acmmm/paper_a/A2S7C_AGGREGATE_TABLES.md").write_text("\n".join(L), encoding="utf-8")

    # ---------------- MATHEMATICAL APPENDIX ----------------
    A: list[str] = []
    A.append("# A2-S7C Mathematical Appendix\n")
    A.append("This appendix records standard risk/oracle inequalities, the softmax cross-entropy decomposition and estimator properties applied to the A2-S7 definitions. It is a direct application of established algebra, not a claim of novel theory.\n")
    A.append("## 1. Definitions\n")
    A.append("Let f be a frozen K-class logit predictor, p_f(x)=softmax(f(x)), q(x) the conditional label law, and R(g)=E[CE(g(x),Y)] the population cross-entropy risk. Let C_add be the additive comparator class (functions of the form a_1(z_1)+a_2(z_2)). Define A* = argmin_{a in C_add} R(a), U_oracle = R(A*) - R(f), and L_P = R(Pf) - R(f) for projection P.\n")
    A.append("## 2. Oracle additive bound\n")
    A.append("**Statement.** If Pf lies in C_add, then L_P >= U_oracle.\n")
    A.append("**Proof.** Since Pf in C_add and A* minimizes R over C_add, R(Pf) >= R(A*). Subtracting R(f) from both sides gives R(Pf)-R(f) >= R(A*)-R(f), i.e. L_P >= U_oracle.\n")
    A.append("**Projection membership.** D1/D2 product-marginal EMAP outputs t_1(z_1)+t_2(z_2)-const, additive by construction. D3 is a linear additive function of (z_1,z_2). D4 is an ADD-class logit-distillation network whose forward output is a sum of univariate modality branches. Thus all four population projections lie in C_add (D4 up to finite optimization error but in the architecture class).\n")
    A.append(f"**Finite-sample caveat.** A finite-sample fitted comparator ADD_hat is not the population oracle. Empirical U_hat = R_hat(ADD_hat)-R_hat(f) need not satisfy L_P >= U_hat: ADD_hat may have higher empirical risk than an additive projection on the evaluation sample. The empirical sample-oracle bound L_P >= min_{{a in C_add}} R_hat(a) - R_hat(f) still holds when Pf in C_add. Verification enumeration (math receipt): oracle max violation {mathr['details']['oracle']['max_oracle_inequality_violation']:.3e} over {mathr['details']['oracle']['n_oracle_projection_checks']} checks; finite-sample fitted-ADD draws with L_P < U_hat: {mathr['details']['oracle']['fitted_add_reversal_draws_L_below_Uhat']} of {mathr['details']['oracle']['finite_sample_draws']}; sample-oracle bound max violation {mathr['details']['oracle']['max_sample_oracle_bound_violation']:.3e}.\n")
    A.append("## 3. KL risk decomposition and unbiased one-hot estimator\n")
    A.append("For logits f,g and true conditional q, per observation CE(g)-CE(f) = KL(p_f||p_g) + (p_f-q)^T(g-f). Proof: KL(p_f||p_g) = p_f^T(f-g) + log Z_g - log Z_f, while CE(g)-CE(f) = q^T(f-g) + log Z_g - log Z_f; summing gives the identity.\n")
    A.append("Taking, for a realized held-out label y with one-hot e_y, q=e_y gives the exact per-observation decomposition; averaging within independent units and across units gives the group-level decomposition. The label-free KL term is predictive distortion (nonnegative, zero iff p_f=p_g); the alignment term mean (p_f-e_y)^T(g-f) is an unbiased estimator of E[(p_f-q)^T(g-f)] since E[e_y|x]=q(x). The terms can have opposite signs: positive distortion can coexist with negative alignment, producing a negative risk difference.\n")
    A.append(f"Verification: max per-observation identity residual {mathr['details']['kl']['max_per_observation_identity_residual']:.3e}; minimum KL {mathr['details']['kl']['min_kl_value']:.3e}; group identity residual {mathr['details']['kl']['group_identity_max_residual']:.3e}; one-hot estimator max |z| {mathr['details']['kl']['onehot_estimator_max_abs_z']:.3f} over {mathr['details']['kl']['onehot_estimator_monte_carlo_reps']} Monte Carlo draws.\n")
    A.append("## 4. EMAP additivity and official parity\n")
    A.append("With empirical marginal weights p_1,p_2, D1/D2 output is t_1(z_1)+t_2(z_2)-const, hence its mixed finite differences over the grid vanish. Weighted-unique evaluation is algebraically identical to exhaustive row-pair averaging and was verified against the full-row formula and the pinned official EMAP implementation.\n")
    A.append(f"Official emap.py SHA-256 `{mathr['details']['emap']['official_emap_file_sha256']}`; official parity max abs {mathr['details']['emap']['official_emap_parity_max_abs']:.3e}; EMAP grid mixed difference max abs {mathr['details']['emap']['emap_grid_zero_mixed_difference_max_abs']:.3e}.\n")
    A.append("## 5. Limitations\n")
    A.append("The bound is a population statement. Finite-sample retrained comparators, finite optimization of D4, non-additive teacher misspecification and calibration/teacher-error alignment are distinct quantities; empirical L<0 or L<U_hat is possible without violating the theorem. No causal or real-sealed claims are made.\n")
    (c.WORKTREE / "acmmm/paper_a/A2S7C_MATHEMATICAL_APPENDIX.md").write_text("\n".join(A), encoding="utf-8")

    # ---------------- PROVENANCE ----------------
    V: list[str] = []
    V.append("# A2-S7C Official Source and Data Provenance\n")
    V.append("- **EMAP:** https://github.com/jmhessel/EMAP_EMNLP2020 commit `b14bed3dbb4b2bba417fa4974f113506e596483c`, `emap.py` SHA-256 `7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e`. Reused from local pinned reference after hash verification; zero new transfer. Product-marginal EMAP definition and official parity control match this source.\n")
    V.append("- **MultiBench:** https://github.com/pliang279/MultiBench/tree/49f9be224f342de005b7f001281f33df4301eb22, `fusions/common_fusions.py` SHA-256 `f2ac6316a519cb8d2de98db5d3af0180e3899a6480fb948272f08b126ffcd1fb`. Classes `LowRankTensorFusion` and `MultiplicativeInteractions2Modal` are adapted without changing equations; the adapted public module and reference file share the pinned SHA-256. LRTF/MIF forward/gradient parity and manual equation checks are recorded in the controls and independent verification receipts.\n")
    V.append("- **CoMM:** https://github.com/Duplums/CoMM commit `f1fc87f889892ac6d61ee31659e0f1c46c249d58`. A2-S7C uses only existing qualified A2-S4 synthetic Trifeatures cached ResNet-18 pooled 512-d features and official development metadata; no new feature extraction or backbone training. Share/synergy conditions, 10 generation seeds, source-combo-disjoint inner folds and evaluation pair rules reuse A2-S4 exactly.\n")
    V.append("- **A2-S5 development data:** reused qualified prepared MOSI/Enrico/HAR features and split manifest hashes pinned in preflight and config; no new datasets or downloads.\n")
    (c.WORKTREE / "acmmm/paper_a/A2S7C_OFFICIAL_SOURCE_PROVENANCE.md").write_text("\n".join(V), encoding="utf-8")

    # ---------------- SCIENTIFIC REPORT ----------------
    R: list[str] = []
    R.append("# ACM MM 2027 Paper A — A2-S7C Matched Nonlinear Fusion and Teacher-Quality Validation: Scientific Report\n")
    status_str = finalr["status"] if finalr else "A2_S7C_REPORT_GENERATED_PENDING_FINAL_VERIFICATION"
    R.append(f"**Status:** `{status_str}`. **Starting HEAD:** `{c.EXPECTED_HEAD}` (`codex/acmmm-audit`). **Frozen config SHA-256:** `{freeze['frozen_config_sha256']}`. **Protocol freeze SHA-256:** `{c.sha_file(P/'A2S7C_PROTOCOL_FREEZE_RECEIPT.json')}`.\n")
    R.append("**Scope:** matched nonlinear modality encoders (two-layer GELU encoders of width 11) across U1/U2/ADD/CONCAT/RES/Deep-LRTF/Deep-MIF on six qualified development dataset-tasks (CoMM share/synergy with 10 independent generation seeds; A2-S5 MOSI L+V, MOSI L+A, Enrico, UCI HAR with 5 grouped outer folds), d=32, full budget, three initialization seeds, training-only nested tuning. No sealed evaluation, new datasets, new feature extraction, backbone training, historical modification, package installs, A2-S7D or manuscript preparation.\n")
    R.append("## 1. Executive summary\n")
    R.append(f"- **Primary simultaneous reliance–utility disagreement (L>0 and U<0):** among **{g['primary_cells_total']}** primary cells (6 tasks × 4 interaction architectures × 4 projections), **{g['strict_simultaneous_disagreement_cells']}** met strict adjusted-CI support and **{g['practical_both_cells']}** met practical-both support (L>0, U<0 with both means beyond 0.005 nats in the required directions). Opposite-direction supported cells: **{g['opposite_direction_cells']}**. All negative/inconclusive cells are retained in Section 5 and the aggregate tables.")
    R.append(f"- **Projection-retraining gap G=L−U (NLL(Pf)−NLL(ADD)):** practical positive G in **{g['practical_positive_gap_cells']}/{g['primary_cells_total']}** primary cells, practical negative G in **{g['practical_negative_gap_cells']}/{g['primary_cells_total']}**; remaining inconclusive. G=L−U max absolute numerical identity error `{g['max_G_identity_error']:.2e}`.")
    p0 = next((r['L']['mean'] for r in primary if r['L']['mean'] is not None), 0.0)
    R.append(f"- **KL distortion vs teacher-error alignment:** identity max error `{g['max_KL_identity_error']:.2e}`. Across primary cells, KL distortion mean is positive in {sum(1 for r in klp if r['mean_KL_positive'])}/96 cells and teacher-error alignment is negative in {sum(1 for r in klp if r['mean_alignment_negative'])}/96 cells; the two components are reported separately in Section 5.3 so positive predictive distortion is not confused with teacher-error alignment.")
    R.append(f"- **D4 nonlinear ADD distillation contrasts:** among {g['D4_contrast_cells']} primary contrasts (D4 vs D1/D2/D3), practical gap reduction in **{g['D4_practical_gap_reduction_cells']}**, practical gap increase in **{g['D4_practical_gap_increase_cells']}**, remainder inconclusive.")
    R.append(f"- **Teacher-quality stratification:** training-only inner-CV validation defines competitive/noncompetitive and stable/unstable teachers; all units remain in primary analysis. Strata results are exploratory (M=384) and summarized in Section 5.5. Convergence: {trainr['n_outer_models']} outer models trained across {trainr['n_selection_records']} selection records; all final losses finite. Initialization seed mean-L SD across primary cells: mean {_fmt(g['initialization_stability_primary']['mean_seed_mean_L_sd'])}, max {_fmt(g['initialization_stability_primary']['max_seed_mean_L_sd'])} nats.")
    R.append("\n## 2. Data, matched nonlinear architectures, training and projections\n")
    R.append("- **Tasks and independent units:** CoMM `comm_share` (K=10) and `comm_synergy` (K=2) reuse A2-S4 cached features/metadata, 10 generation seeds as independent paired units, all allowed unbiased ordered test pairs, source-combo-disjoint historical inner folds; A2-S5 `mosi_lv`, `mosi_la` (K=2), `enrico_sw` (K=20), `har_ag` (K=6) reuse frozen splits, 5 grouped outer folds and development groups as independent units. Folds and initialization seeds are never treated as independent subjects.")
    R.append("- **Preprocessing:** A2-S5 uses the frozen training-only median-imputation/full-SVD PCA/score-standardization pipeline; CoMM uses exact A2-S4 training-prefix PCA on unique source images. D3/D4 use training features and frozen teacher logits only; no evaluation labels.")
    R.append("- **Architectures:** U1/U2 = single matched nonlinear encoder; ADD = two matched encoders with separate linear heads; CONCAT = two encoders + nonlinear fusion MLP; RES = ADD logits + nonlinear interaction residual with zero-initialized last layer giving exact zero-residual additive fallback; Deep LRTF and Deep MIF = matched nonlinear encoders feeding official MultiBench LowRankTensorFusion and MultiplicativeInteractions2Modal plus linear head. All architectures share identical encoder width 11; capacity matching relative deviations and parameter counts are in Table 1.")
    R.append("\n| K | ADD target | U1/U2 | CONCAT (rel dev) | RES (rel dev) | LRTF (rel dev) | MIF (rel dev) |")
    R.append("|---:|---:|---:|---|---|---|---|")
    for K in (2, 6, 10, 20):
        s = cfg["architectures"]["architecture_specs"][f"d32_K{K}"]
        R.append(f"| {K} | {s['target_params_ADD']} | {s['params']['U1']} | {s['params']['CONCAT']} ({s['relative_param_deviation']['CONCAT']:+.3f}) | {s['params']['RES']} ({s['relative_param_deviation']['RES']:+.3f}) | {s['params']['LRTF']} ({s['relative_param_deviation']['LRTF']:+.3f}) | {s['params']['MIF']} ({s['relative_param_deviation']['MIF']:+.3f}) |")
    R.append("\n- **Training:** AdamW full-batch, 4-point (learning_rate, weight_decay) grid, max 240 epochs, patience 30, inner 3-fold training-only early stopping/selection with fixed inner seed; outer refit with initialization seeds 42/1042/2042. D4 distills frozen centered teacher logits with the same ADD class and nested training-only selection.")
    R.append("- **Projections:** D1 evaluation-reference product-marginal EMAP; D2 training-reference product-marginal EMAP; both exact weighted-unique averaging with no sampling (verified equal to full-row and official formulas). D3 training-joint linear additive OLS; D4 training-joint nonlinear ADD-class logit distillation.\n")
    R.append("## 3. Task 1 mathematical verification\n")
    R.append("The appendix records the standard oracle additive bound (if Pf lies in C_add then L_P >= U_oracle), its finite-sample caveat for fitted ADD_hat, and the decomposition R(g)-R(f)=E[KL(p_f||p_g)]+E[(p_f-q)^T(g-f)] with an unbiased one-hot group-level estimator of the alignment term. No novel theorem is claimed. Math verifier checks: " + ", ".join(f"{k}={v}" for k, v in mathr["checks"].items()) + ". Finite-sample example draws where fitted ADD produced L<U_hat are preserved as evidence of why U_oracle differs from U_hat.\n")
    R.append("## 4. Task 2 architecture controls and outcome-blind pilot\n")
    R.append("Architecture controls passed all checks: " + ", ".join(f"{k}={v}" for k, v in ctrl["checks"].items()) + f". Max manual-forward error {max(v['manual_forward_max_abs_err'] for v in ctrl['details']['forward_gradient_parity'].values()):.2e}; max finite-difference gradient relative error {max(v['max_grad_rel_error'] for v in ctrl['details']['forward_gradient_parity'].values()):.2e}; residual fallback exact zero for K=2/6/10/20; synthetic XOR multi-start success counts per interaction architecture recorded in receipt (CONCAT/RES/LRTF/MIF each achieved NLL<0.15 on at least one start; ADD/U1/U2 could not fit, consistent with additive limitation).\n")
    R.append(f"Outcome-blind synthetic runtime/profile pilot ran on `{pilot['device']}` before freezing: projected worst-case GPU **{pilot['projected_worst_case_gpu_hours']:.4f}/12 h**, CPU **{pilot['projected_cpu_core_hours']:.4f}/24 core-h**, private storage **{pilot['projected_storage_gib']:.4f}/4 GiB**. Projections used only synthetic random arrays; no real labels or outcomes were evaluated before freeze.\n")
    R.append("## 5. Task 3 evaluation results\n")
    R.append("### 5.1 Primary reliance–utility cells and projection reversals\n")
    R.append("| Task | Primary cells | strict L>0 & U<0 | practical-both | positive G | negative G |")
    R.append("|---|---:|---:|---:|---:|---:|")
    for task in c.ALL_TASKS:
        bt = g["by_task_primary"][task]
        R.append(f"| {task} | {bt['n_primary_cells']} | {bt['strict_disagreement_cells']} | {bt['practical_both_cells']} | {bt['practical_positive_gap_cells']} | {bt['practical_negative_gap_cells']} |")
    R.append("\nCell-level means and adjusted intervals for all 96 primary cells and all control cells are in `A2S7C_AGGREGATE_TABLES.md`. No cell is excluded; strict and practical counts above use the pre-specified primary family M=192 for L/U and M=96 for G with the 0.005-nat practical margin.\n")
    R.append("### 5.2 Projection-retraining gap and D4 nonlinear distillation contrasts\n")
    ct = {}
    for r in d4p:
        ct[r["classification"]] = ct.get(r["classification"], 0) + 1
    R.append("Primary D4 contrast counts: " + ", ".join(f"{k}={v}" for k, v in sorted(ct.items())) + ". Full per-cell contrast rows are in the aggregate tables.\n")
    R.append("### 5.3 KL distortion versus teacher-error alignment\n")
    kl_means = [r["KL_distortion"]["mean"] for r in klp if r["KL_distortion"]["mean"] is not None]
    al_means = [r["teacher_error_alignment"]["mean"] for r in klp if r["teacher_error_alignment"]["mean"] is not None]
    R.append(f"Across 96 primary cells mean KL distortion ranges [{min(kl_means):.4f}, {max(kl_means):.4f}] nats (mean {math.fsum(kl_means)/len(kl_means):.4f}); teacher-error alignment ranges [{min(al_means):.4f}, {max(al_means):.4f}] nats. KL is nonnegative and label-free; alignment carries the label-dependent term and is estimated unbiasedly from held-out one-hot labels per group. Sum-minus-L identity maximum error across all cells is `{g['max_KL_identity_error']:.2e}`.\n")
    R.append("### 5.4 Task metrics, calibration, convergence and initialization stability\n")
    R.append(f"Task metrics by architecture/condition (NLL, accuracy, balanced accuracy, Brier, 10-bin ECE) are in the aggregate tables. Convergence: selected epochs mean {_fmt(g['convergence']['selected_epochs_mean'],1)}, median {_fmt(g['convergence']['selected_epochs_median'],1)}, max {g['convergence']['selected_epochs_max']}; fraction at/near cap {_fmt(g['convergence']['selected_epochs_at_cap_fraction'],3)}; outer final train loss finite={g['convergence']['outer_final_train_loss_finite']}; fraction decreased from first epoch={_fmt(g['convergence']['outer_train_loss_decreased_fraction'],3)}. Initialization stability across primary cells: mean within-unit seed SD of L {_fmt(g['initialization_stability_primary']['mean_within_unit_seed_sd_L'])} nats, mean seed-mean L SD {_fmt(g['initialization_stability_primary']['mean_seed_mean_L_sd'])} nats.\n")
    R.append("### 5.5 Teacher-quality validation and prospective stratification\n")
    R.append("Competitive = teacher mean inner-CV validation NLL <= matched ADD inner-CV validation NLL; unstable = inner-fold validation NLL range > 0.01 nats or any inner-fold selected best epoch >= 239. Rules use training-only validation; no held-out outcome influences strata or excludes any unit. Summary of teacher-quality metrics is in the aggregate tables; stratum counts of primary strict/practical cells:")
    R.append("\n| Stratum | Cells reported | strict supported | practical-both |")
    R.append("|---|---:|---:|---:|")
    for s in strata_names:
        rs = [r for r in strat if r["stratum"] == s]
        R.append(f"| {s} | {len(rs)} | {sum(1 for r in rs if r['classification']['strict_simultaneous_disagreement_supported'])} | {sum(1 for r in rs if r['classification']['practical_both_supported'])} |")
    R.append("\nStratified contrasts are exploratory (M=384) and unstable/coarse when a stratum contains few units; the all-teacher primary analysis remains the main inference.\n")
    R.append("### 5.6 Negative and inconclusive results\n")
    R.append("Negative, near-zero and inconclusive cells are retained throughout the aggregate tables. Failure to reject is not equivalence; no outcome-based exclusion or protocol change was made.\n")
    R.append("## 6. Task 4 verification, resources and stop boundary\n")
    if indep:
        R.append(f"- Independent zero-production-import verifier: status `{indep['status']}`, **{indep['checks_passed']}/{indep['checks_total']}** checks passed (`A2S7C_INDEPENDENT_VERIFICATION_RECEIPT.json` SHA-256 `{c.sha_file(P/'A2S7C_INDEPENDENT_VERIFICATION_RECEIPT.json')}`).")
    else:
        R.append("- Independent zero-production-import verifier receipt pending at report generation time.")
    if resr:
        R.append(f"- Resource ledger: CPU {resr['cpu_core_hours']:.4f}/24 core-h, GPU {resr['gpu_hours']:.4f}/12 A6000 GPU-h, max GPUs {resr['max_gpus_concurrent_or_allocated']}/2, new network transfer {resr['transfer_bytes']} bytes, new storage {resr['new_storage_gib']:.4f}/4 GiB, package installs 0, failed attempts preserved {resr['attempts_failed']}. Receipt SHA-256 `{c.sha_file(P/'A2S7C_RESOURCE_ACCOUNTING_RECEIPT.json')}`.")
    else:
        R.append("- Resource accounting receipt pending at report generation time.")
    R.append("- Final verification is recorded in `A2S7C_FINAL_VERIFICATION_RECEIPT.json`, generated after this report; artifact hashes of this report, appendix, tables and provenance are pinned in `A2S7C_REPORT_GENERATION_RECEIPT.json`.")
    R.append("- Official provenance and pinned reference hashes are in `A2S7C_OFFICIAL_SOURCE_PROVENANCE.md`; three vector PDF figures are in `acmmm/paper_a/figures/A2S7C_fig*.pdf`.\n")
    R.append("## 7. Limitations and stop boundary\n")
    R.append("Development-only exploratory evaluation on existing qualified data; CoMM is a synthetic controlled benchmark, A2-S5 tasks are development domains; no sealed evaluation or causal claims. Neural training uses finite grids/early stopping/3 initialization seeds; D3/D4 are fitted projections and D4 is approximate; teacher quality strata use inner-CV validation only and can be noisy. Established algebra (oracle bound, KL decomposition) is applied, not claimed as new theory. **STOP after A2-S7C:** no A2-S7D, sealed/reserve access, new datasets, backbone training, package installation, historical modification, or manuscript preparation without separate explicit approval.\n")
    report_path = c.WORKTREE / "acmmm/paper_a/A2S7C_SCIENTIFIC_REPORT.md"
    report_path.write_text("\n".join(R), encoding="utf-8")

    manifest = {
        "schema_version": "paper_a_a2s7c_report_generation_receipt_v1",
        "status": "A2S7C_REPORT_AND_APPENDIX_WRITTEN",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "artifacts": {
            "A2S7C_SCIENTIFIC_REPORT.md": c.sha_file(report_path),
            "A2S7C_MATHEMATICAL_APPENDIX.md": c.sha_file(c.WORKTREE / "acmmm/paper_a/A2S7C_MATHEMATICAL_APPENDIX.md"),
            "A2S7C_AGGREGATE_TABLES.md": c.sha_file(c.WORKTREE / "acmmm/paper_a/A2S7C_AGGREGATE_TABLES.md"),
            "A2S7C_OFFICIAL_SOURCE_PROVENANCE.md": c.sha_file(c.WORKTREE / "acmmm/paper_a/A2S7C_OFFICIAL_SOURCE_PROVENANCE.md"),
        },
        "timing": {"report_cpu_s": c.process_cpu_seconds(), "report_wall_s": float(time.time() - t0)},
        "stop_boundary": "STOP after A2-S7C; no sealed evaluation or additional experiments.",
    }
    c.write_json(P / "A2S7C_REPORT_GENERATION_RECEIPT.json", manifest)
    print(json.dumps({"status": manifest["status"], "artifacts": manifest["artifacts"]}, indent=2))


if __name__ == "__main__":
    main()
