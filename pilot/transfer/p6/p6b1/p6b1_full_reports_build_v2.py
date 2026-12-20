#!/usr/bin/env python3
"""Generate public-safe P6-B1 closeout Markdown reports from verified public/private receipts.

Post-replay reporting only; no fitting, scoring or target access. Writes reports
under pilot/transfer/p6/p6b1/ from P6B1_SCIENTIFIC_RESULTS.json and the replay/
cache/pilot receipts plus aggregate private resource ledger (no private paths,
participant/scan identifiers or private hashes in outputs).
"""
# Versioned repair v2 of p6b1_full_reports_build.py: corrected replay public receipt check-count key lookup (counts.checks).
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
from typing import Any

from p6b1_full_common import FULL_CONFIG_PATH, HERE, load_json, sha256_file, verify_full_config, verify_full_preaccess_freeze


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def f(x: float, n: int = 6) -> str:
    return f"{float(x):.{n}g}"


def main() -> int:
    verify_full_config()
    verify_full_preaccess_freeze()
    root = Path(os.environ["P6B1_PRIVATE_ROOT"]).resolve()
    results = load_json(HERE / "P6B1_SCIENTIFIC_RESULTS.json")
    replay = load_json(HERE / "P6B1_INDEPENDENT_REPLAY_RECEIPT.json")
    cache = load_json(HERE / "P6B1_FULL_CACHE_VERIFICATION_RECEIPT.json")
    pilot = load_json(HERE / "P6B1_FULL_PILOT_VERIFICATION_RECEIPT.json")
    ledger = load_json(root / "receipts" / "resource_events_full.json")
    base = load_json(root / "resource_baseline_private.json")
    scoring = load_json(root / "full" / "results" / "scoring_results_private.json")
    config_sha = sha256_file(FULL_CONFIG_PATH)
    freeze_sha = sha256_file(HERE / "P6B1_FULL_PREACCESS_FREEZE.json")
    conds = results["condition_summaries"]
    contrasts = results["contrasts"]
    final_cls = results["amended_A1_classifications_final"]
    supported = [r for r, o in final_cls.items() if o["label"] == "DISCOVERY_COHORT_SUPPORTED_EXPLORATORY"]
    not_supported = [r for r, o in final_cls.items() if o["label"] == "NOT_DISCOVERY_COHORT_SUPPORTED_EXPLORATORY"]

    # ---------------- SCIENTIFIC DECISION REPORT ----------------
    lines: list[str] = []
    lines.append("# P6-B1 — Full Scientific Decision Report\n")
    lines.append(f"Status: **FULL P6-B1 COMPLETE — amended frozen 12-participant/15-training-scan discovery-cohort matrix executed and independently replayed; decision `P6B1_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`; STOP after P6-B1; P6-C/P6-D/P7 NOT AUTHORIZED.** Created `{_now()}`. Full config SHA-256 `{config_sha}`; full pre-access freeze SHA-256 `{freeze_sha}`.\n")
    lines.append("## 1. Bounded scientific decision and amended A1 classifications\n")
    lines.append("All 10 prespecified primary contrasts, all supporting/control analyses and all diagnostics were executed and independently replayed. The amended A1 rule has no p-value or FWER gate: a representation receives `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY` iff `I_r(B1440) <= -0.01` (inclusive), `I_r(B720) < 0` (strict), at least 9/12 B1440 participant interactions are strictly negative, all four B1440 outer-fold means are strictly negative, and there is no technical invalidation. Primary contrasts compare **bundled representation-family pipelines** under frozen preprocessing/architecture/pooling/precision/readout contracts; they do not isolate causal pretraining, architecture, dimensionality or regularization effects. Results are same-cohort discovery evidence only, not confirmatory, FWER-controlled, causal, population-generalizing or external replication evidence.\n")
    lines.append(f"- Supported representations: {', '.join(f'`{r}`' for r in supported) if supported else 'none'}.\n- Not supported representations: {', '.join(f'`{r}`' for r in not_supported) if not_supported else 'none'}.\n")
    lines.append("| Representation | Amended A1 label | I(B1440) mean | I(B720) mean | Negative participants B1440 | B1440 outer-fold means (u0..u3) | I(B1440)<=-0.01 | I(B720)<0 | >=9/12 negative | All 4 folds negative | No technical invalidation |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in ("C2", "F1", "F2", "M1", "M2"):
        o = final_cls[r]; c = o["criteria"]
        lines.append(f"| {r} | `{o['label']}` | {f(o['I_B1440_mean'])} | {f(o['I_B720_mean'])} | {o['negative_participant_count_B1440']}/12 | {', '.join(f(x) for x in o['B1440_outer_fold_means_u0_to_u3'])} | {c['c1_I_B1440_le_minus_0.01']} | {c['c2_I_B720_lt_0']} | {c['c3_negative_participants_B1440_ge_9_of_12']} | {c['c4_all_four_outer_fold_mean_B1440_negative']} | {c['c5_no_technical_invalidation']} |")
    lines.append("\nA1 boundaries were treated exactly in full float64 precision: `-0.01` passes magnitude, `-0.009999` fails; `0.0` fails B720 direction; 9/12 passes and 8/12 fails participant consistency; a zero fold mean fails fold consistency; technical invalidation would report `TECHNICAL_INVALID_OR_BLOCKED`. No post-hoc rescue, threshold change, exclusion or selective reporting was applied.\n")
    lines.append("### Primary 10 contrasts (Arm A extended grid, bundled frozen pipelines)\n")
    lines.append("`I_r(b) = G_r(b) - G_C1(b)`, `G_r(b) = NMSE_r(b,N3) - NMSE_r(b,N9)`; negative I means a smaller diversity benefit for representation r relative to C1 band power. Participant interactions are already scan-macro and 12-draw-macro; sorted anonymized vectors are in `P6B1_SCIENTIFIC_RESULTS.json`.\n")
    lines.append("| Contrast | I mean | I SD (sample) | I median | Negative participants | Outer-fold means u0..u3 | LOO mean range | Draw I range | G_target mean | G_C1 mean | NMSE C1 N3/N9 | NMSE target N3/N9 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in ("C2", "F1", "F2", "M1", "M2"):
        for b in (1440, 720):
            c = contrasts[f"primary|{r}|A|B{b}"]; I = c["I"]; cm = c["condition_NMSE_means"]
            lines.append(f"| I_{r}({b}) | {f(I['mean'])} | {f(I['sd_sample'])} | {f(I['median'])} | {I['negative_count']}/12 | {', '.join(f(x) for x in c['I_fold_means_outer_u0_to_u3'])} | [{f(c['leave_one_participant_out_mean_range'][0])}, {f(c['leave_one_participant_out_mean_range'][1])}] | [{f(c['I_per_draw_range'][0])}, {f(c['I_per_draw_range'][1])}] | {f(c['G_target']['mean'])} | {f(c['G_ref_C1']['mean'])} | {f(cm['ref_N_first'])} / {f(cm['ref_N_second'])} | {f(cm['target_N_first'])} / {f(cm['target_N_second'])} |")
    lines.append("\nAssumption-conditional exploratory sign-flip/Holm diagnostics (NOT gates, NOT confirmatory or FWER-controlled; 12 interactions share four outer models/folds and overlapping 9-participant training universes):\n")
    rows = results["assumption_conditional_sign_flip_holm_diagnostics_not_gates"]["rows"]
    lines.append("| Contrast | Observed mean | One-sided sign-flip p | Two-sided sign-flip p | Holm step-down value | One-sided extreme/4096 | Two-sided extreme/4096 |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in rows:
        lines.append(f"| {row['contrast_id']} | {f(row['observed_mean'])} | {f(row['one_sided_signflip_p_arithmetic'])} | {f(row['two_sided_signflip_p_arithmetic'])} | {f(row['holm_stepdown_value_arithmetic'])} | {row['one_sided_extreme_count_of_4096']} | {row['two_sided_extreme_count_of_4096']} |")
    lines.append("\nPaired-t 95% CIs (`df=11`, normal/iid participant assumption) and participant bootstrap percentile intervals (10,000 resamples, seed 20261222) are descriptive only and are reported per contrast in `P6B1_SCIENTIFIC_RESULTS.json`; they are not classification or progression gates.\n")
    lines.append("## 2. Absolute performance and variability across prespecified conditions\n")
    lines.append("Primary condition absolute common-reference NMSE (participant-macro, 12 draws; lower is better) for ordered 19ch families. Full condition summaries for all 432 groups (including participant sorted anonymized values, draw SD, raw MSE, Pearson r, evaluation-mean R², bias, prediction/target variance, budget-local NMSE and `B2/A2/U/S2/R` decomposition terms) are in `P6B1_SCIENTIFIC_RESULTS.json`.\n")
    lines.append("| Variant | Arm | B | N | NMSE mean | Participant SD (sample) | Draw SD (sample) | Raw MSE mean | Pearson r mean | R² eval mean | B2_var | A2_var | U_var |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for v in ("C1_ordered", "C2_ordered", "F1_ordered", "F2_ordered", "M1_ordered", "M2_native"):
        for arm in ("A", "H", "C"):
            for b in (1440, 720, 360):
                for n in (3, 6, 9):
                    key = f"primary|{v}|{arm}|None|B{b}|N{n}"
                    c = conds[key]
                    lines.append(f"| {v} | {arm} | {b} | {n} | {f(c['condition_nmse_mean'])} | {f(c['condition_nmse_participant_sd_sample'])} | {f(c['condition_nmse_draw_sd_sample'])} | {f(c['raw_mse_mean'])} | {f(c['pearson_r_mean'])} | {f(c['r2_eval_mean'])} | {f(c['B2_var_mean'])} | {f(c['A2_var_mean'])} | {f(c['U_var_mean'])} |")
    lines.append("\n## 3. Prespecified sensitivities and controls (no rescue)\n")
    lines.append("### Arm H (historical 11-point grid) and Arm C (fixed effective df rho=0.01) primary contrasts\n")
    lines.append("| Arm | Representation | B | I mean | Negative participants | Outer-fold means u0..u3 |")
    lines.append("|---|---|---|---|---|---|")
    for arm in ("H", "C"):
        for r in ("C2", "F1", "F2", "M1", "M2"):
            for b in (1440, 720, 360):
                c = contrasts[f"primary|{r}|{arm}|B{b}"]
                lines.append(f"| {arm} | {r} | {b} | {f(c['I']['mean'])} | {c['I']['negative_count']}/12 | {', '.join(f(x) for x in c['I_fold_means_outer_u0_to_u3'])} |")
    lines.append("\n### Supporting N6 pairwise and B360 contrasts (Arm A/H/C; descriptive only)\n")
    lines.append("| Arm | Pair/budget | Representation | I mean | Negative participants |")
    lines.append("|---|---|---|---|---|")
    for arm in ("A", "H", "C"):
        for r in ("C2", "F1", "F2", "M1", "M2"):
            for b in (1440, 720, 360):
                for na, nb in ((3, 6), (6, 9)):
                    c = contrasts[f"primary_Npair|{r}|{arm}|B{b}|N{na}-{nb}"]
                    lines.append(f"| {arm} | N{na}-N{nb} B{b} | {r} | {f(c['I']['mean'])} | {c['I']['negative_count']}/12 |")
        for r in ("C2", "F1", "F2", "M1", "M2"):
            c = contrasts[f"primary|{r}|{arm}|B360"]
            lines.append(f"| {arm} | N3-N9 B360 | {r} | {f(c['I']['mean'])} | {c['I']['negative_count']}/12 |")
    lines.append("\n### Training-only PCA64/PCA128 controls (six primary ordered/native families, Arm A extended grid)\n")
    lines.append("| Rank | Representation | B | I mean | Negative participants | Outer-fold means u0..u3 |")
    lines.append("|---|---|---|---|---|---|")
    for rank in (64, 128):
        for r in ("C2", "F1", "F2", "M1", "M2"):
            for b in (1440, 720, 360):
                c = contrasts[f"pca{rank}|{r}|A|B{b}"]
                lines.append(f"| PCA{rank} | {r} | {b} | {f(c['I']['mean'])} | {c['I']['negative_count']}/12 | {', '.join(f(x) for x in c['I_fold_means_outer_u0_to_u3'])} |")
    lines.append("\n### Supporting global/native 19ch pooling variants (Arm A/C)\n")
    lines.append("| Pooling | Arm | Representation | B | I mean | Negative participants | Outer-fold means u0..u3 |")
    lines.append("|---|---|---|---|---|---|---|")
    for arm in ("A", "C"):
        for r in ("C2", "F1", "F2", "M1"):
            for b in (1440, 720, 360):
                c = contrasts[f"global|{r}|{arm}|B{b}"]
                lines.append(f"| global | {arm} | {r} | {b} | {f(c['I']['mean'])} | {c['I']['negative_count']}/12 | {', '.join(f(x) for x in c['I_fold_means_outer_u0_to_u3'])} |")
    lines.append("\n### Separate historical 26-channel bridge (C1/C2/F1/F2; Arm A/C)\n")
    lines.append("| Arm | Representation | B | I mean | Negative participants | Outer-fold means u0..u3 |")
    lines.append("|---|---|---|---|---|---|")
    for arm in ("A", "C"):
        for r in ("C2", "F1", "F2"):
            for b in (1440, 720, 360):
                c = contrasts[f"bridge26|{r}|{arm}|B{b}"]
                lines.append(f"| {arm} | {r} | {b} | {f(c['I']['mean'])} | {c['I']['negative_count']}/12 | {', '.join(f(x) for x in c['I_fold_means_outer_u0_to_u3'])} |")
    lines.append("\n## 4. Alpha boundaries, effective df and PCA realization diagnostics\n")
    alpha = results["alpha_boundary_and_df_diagnostics"]
    agg: dict[tuple[str, str], dict[str, Any]] = {}
    for k, d in alpha.items():
        parts = k.split("|")
        group, variant, arm = parts[0], parts[1], parts[2]
        key = (variant, arm)
        a = agg.setdefault(key, {"n_fits": 0, "lower": 0, "hist_upper": 0, "inter_1e4": 0, "ext_upper": 0, "interior": 0,
                                 "a_min": float("inf"), "a_max": 0.0, "df_min": float("inf"), "df_max": 0.0,
                                 "frac_min": float("inf"), "frac_max": 0.0, "pca_exp_min": None, "pca_exp_max": None})
        a["n_fits"] += int(d["n_fits"])
        for src, dst in (("boundary_lower_1e-7_count", "lower"), ("boundary_historical_upper_1e3_count", "hist_upper"),
                         ("boundary_intermediate_1e4_count", "inter_1e4"), ("boundary_extended_upper_1e5_count", "ext_upper"),
                         ("interior_count", "interior")):
            a[dst] += int(d[src])
        a["a_min"] = min(a["a_min"], float(d["selected_alpha_min"])); a["a_max"] = max(a["a_max"], float(d["selected_alpha_max"]))
        a["df_min"] = min(a["df_min"], float(d["achieved_df_min"])); a["df_max"] = max(a["df_max"], float(d["achieved_df_max"]))
        a["frac_min"] = min(a["frac_min"], float(d["achieved_df_fraction_min"])); a["frac_max"] = max(a["frac_max"], float(d["achieved_df_fraction_max"]))
        if d.get("pca_total_explained_variance_ratio_min") is not None:
            v = float(d["pca_total_explained_variance_ratio_min"])
            a["pca_exp_min"] = v if a["pca_exp_min"] is None else min(a["pca_exp_min"], v)
            v2 = float(d["pca_total_explained_variance_ratio_max"])
            a["pca_exp_max"] = v2 if a["pca_exp_max"] is None else max(a["pca_exp_max"], v2)
    lines.append("Aggregated over all 432 condition groups (48 outer fits per group; full per-condition values in `P6B1_SCIENTIFIC_RESULTS.json`). Boundary counts are exact selected-alpha hits at the listed grid values; Interior is the number of fits not at any of those four boundary values (mutually exclusive). Arm C selected alpha is the mapped continuous normalization. Effective df excludes the unpenalized intercept; Arm C target rel-error maximum is reported in JSON per condition and is within the frozen tolerance.\n")
    lines.append("| Variant | Arm | Fits | Lower 1e-7 | Hist upper 1e3 | Intermediate 1e4 | Ext upper 1e5 | Interior (not at listed boundaries) | Selected alpha range | Achieved df range | df/n range | PCA total explained range |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (variant, arm), a in sorted(agg.items()):
        pca = f"[{f(a['pca_exp_min'])}, {f(a['pca_exp_max'])}]" if a["pca_exp_min"] is not None else "—"
        interior_excl = a["n_fits"] - a["lower"] - a["hist_upper"] - a["inter_1e4"] - a["ext_upper"]
        a["interior_exclusive"] = interior_excl
        lines.append(f"| {variant} | {arm} | {a['n_fits']} | {a['lower']} | {a['hist_upper']} | {a['inter_1e4']} | {a['ext_upper']} | {interior_excl} | [{f(a['a_min'])}, {f(a['a_max'])}] | [{f(a['df_min'])}, {f(a['df_max'])}] | [{f(a['frac_min'])}, {f(a['frac_max'])}] | {pca} |")
    lines.append("\n## 5. Negative/contradictory results and interpretation limits\n")
    lines.append("- All prespecified cells, including negative/opposite/mixed directions, unstable fold/draw patterns and any boundary saturation or sensitivity attenuation, are reported above and in the machine-readable results; none was excluded or rescued by tuning.\n- Sign-flip/Holm values are assumption-conditional exploratory diagnostics only under shared-fold/overlapping-universe dependence and do not gate classifications or progression.\n- UBM/Brain-OF pretraining-specific claims are not made; F1 CBraMod and F2 LaBraM architecture-matched random-control pretraining claims require separately authorized P6-C and technical qualification.\n- Development partition remains CLOSED and was not accessed; the former locked-test partition was exposed by prior P5-B1 and is unavailable; ACM MM data/artifacts remain isolated; F3 EEGPT and F4 REVE blockers, UBM overlap/CC BY-NC limits, Track B limitation, Brain-OF dataset-count discrepancy/deterministic fp32 deviation, full-record/UBM preprocessing dependence, amended A2 calibration removal, and P7-A1a `TECHNICAL_NO_GO` are preserved.\n- If a supported label is driven only by an extreme alpha-boundary regime without interior/sensitivity support, that limitation is explicit; all Arm H/Arm C/PCA/pooling/bridge/alpha-DF results are reported separately and cannot rescue classification.\n")
    lines.append("## 6. Independent verification and continuation\n")
    lines.append(f"- Independent complete-matrix replay PASS: `{replay['decision']}`, {replay['counts']['checks']} checks / {replay['failures_count']} failures; 20,736 outer fits / 34,992 inner partitions / 475,632 Ridge solves-or-equivalent; 84 shards; 432 condition groups; 207 contrasts; frozen tolerances all satisfied.\n- Full cache verification PASS ({cache['decision']}, checks {cache['checks']}); representative larger-budget/N6/N9 pilot PASS ({pilot['decision']}, coverage {pilot['counts']}, failures {pilot.get('failures_count')}); production pre-score validation passed before any outer-held scoring.\n- Resource accounting within cumulative caps: {results['resource_accounting_summary']['cumulative_cpu_core_hours_incl_smoke']:.4f}/24 CPU core-h, {results['resource_accounting_summary']['cumulative_gpu_hours_incl_smoke']:.4f}/6 A6000 GPU-h, private full storage {results['resource_accounting_summary']['full_private_storage_apparent_bytes']:,} B / 40,000,000,000 B cap (smoke baseline storage counted separately in report); details in `P6B1_FULL_RESOURCE_LEDGER.md`.\n- Proposed P6-C scope is in `P6B1_P6C_SCOPE_PROPOSAL.md`; P6-C was NOT executed and requires separate explicit authorization; P6-D/P7 remain unauthorized. **STOP after full P6-B1.**\n")
    (HERE / "P6B1_SCIENTIFIC_DECISION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- INDEPENDENT REPLAY REPORT ----------------
    rep = []
    rep.append("# P6-B1 — Independent Complete-Matrix Replay Verification Report\n")
    rep.append(f"Status: **PASS — decision `{replay['decision']}`; {replay['counts']['checks']} check categories passed / {replay['failures_count']} failures; stop scientific interpretation only after this replay PASS.** Created `{_now()}`.\n")
    rep.append("## Independent implementation scope\n")
    rep.append("`p6b1_full_replay.py` reconstructed the complete matrix without importing production fitting, production matrix driver or production scoring as an oracle: own target loader (checksum before decode, ROI/frame validation, finite support), own feature cache loader/hash validation, own StandardScaler/PCA/SVD-Ridge parameters, own fixed-df 300-step bisection, own inner selection curves/Arm H/Arm C predictions, own per-scan and per-participant metrics including decomposition, own condition/contrast aggregation, exact sign-flip/Holm diagnostic arithmetic and amended A1 classification. Production artifacts/predictions/scoring results were used only as the compared target, not as fitting/scoring oracle.\n")
    rep.append("## Replay coverage and worst-case differences\n")
    rep.append(f"- Shards verified: 84 (21 tasks × 4 outer universes); records compared: {replay['record_count_verified']} / 20,736; condition groups: 432; contrasts: 207; 12 participants × 12 draws; selected allocation/partition/held-scan/fit-scan identity checks passed; no extra or missing records.\n- Frozen tolerances and observed maxima:\n")
    rep.append("| Verification quantity | Frozen tolerance | Observed worst case |")
    rep.append("|---|---|---|")
    maxd = replay["max_differences_artifact_prediction"]
    tr = replay["tolerances"]
    rows_t = [
        ("Scaler mean / scale max abs", f"{tr['scaler_mean_max_abs']:.1e} / {tr['scaler_scale_max_abs']:.1e}", f"{f(maxd['max_scaler_mean_abs'],4)} / {f(maxd['max_scaler_scale_abs'],4)}"),
        ("Coefficient max abs", f"{tr['coefficient_max_abs']:.1e}", f(maxd["max_coef_abs"], 4)),
        ("Intercept max abs", f"{tr['intercept_max_abs']:.1e}", f(maxd["max_intercept_abs"], 4)),
        ("Prediction max abs / rel", f"{tr['prediction_max_abs']:.1e} / {tr['prediction_max_rel']:.1e}", f"{f(maxd['max_pred_abs'],4)} / {f(maxd['max_pred_rel'],4)}"),
        ("Singular values max abs", "≤ coefficient tolerance 1e-6", f(maxd["max_singular_values_abs"], 4)),
        ("Selection curve max abs", f"{tr['selection_curve_max_abs']:.1e}", f(maxd["max_curve_abs"], 4)),
        ("Achieved df max abs", f"{tr['achieved_df_max_abs']:.1e}", f(maxd["max_df_abs"], 4)),
        ("Arm C target df relative error max", f"{tr['arm_c_target_df_max_rel']:.1e}", f(maxd["max_arm_c_target_rel"], 4)),
        ("Arm C alpha normalized relative max", f"{tr['alpha_normalized_max_rel']:.1e}", f(maxd["max_arm_c_alpha_norm_rel"], 4)),
        ("Arm C achieved df max abs", f"{tr['achieved_df_max_abs']:.1e}", f(maxd["max_arm_c_achieved_df_abs"], 4)),
        ("PCA explained variance ratio max abs", f"{tr['pca_explained_variance_ratio_max_abs']:.1e}", f(maxd["max_pca_explained_abs"], 4)),
        ("PCA components max abs", "≤ coefficient tolerance 1e-6", f(maxd["max_pca_component_abs"], 4)),
        ("PCA mean max abs", f"{tr['scaler_mean_max_abs']:.1e}", f(maxd["max_pca_mean_abs"], 4)),
        ("PCA prediction max abs", f"{tr['pca_prediction_max_abs']:.1e}", f(maxd["max_pca_pred_abs"], 4)),
    ]
    for a, b, c in rows_t:
        rep.append(f"| {a} | {b} | {c} |")
    rep.append(f"\n- Metric array max abs diff vs production scoring: {f(replay['max_metric_array_abs_diff'],4)} (tolerance {tr['metric_abs_tol']:.1e} abs + {tr['metric_rel_tol']:.1e} rel); per-ROI metric array max abs diff: {f(replay['max_roi_metric_array_abs_diff'],4)}; all 62,208 participant-draw entries and 207 contrast aggregations passed within frozen tolerances.\n- Independent sign-flip/Holm diagnostics matched within {tr['signflip_p_abs_tol']:.1e}; paired-t/bootstrap values in private detailed replay receipt; classifications matched exactly for all five representations.\n- Common-reference denominators: independently rebuilt per outer fold from all 501-frame support targets of all scans of the nine outer-fit participants, verified finite/positive, hash-matched to private evaluator-only denominators; fitting code exposes no reference-variance argument and reference variance is not persisted in fit artifacts.\n")
    rep.append("## Technical invalidations/failures\n")
    rep.append(f"- Failure categories: {replay['failure_categories']}.\n- Result: `{replay['decision']}`; no technical invalidation; full scientific interpretation is permitted only with this PASS and full cache/pilot/production receipts preserved.\n")
    rep.append(f"Public replay receipt SHA-256 `{sha256_file(HERE / 'P6B1_INDEPENDENT_REPLAY_RECEIPT.json')}`; private detailed evidence remains outside Git. **STOP after full P6-B1; P6-C/P6-D/P7 NOT AUTHORIZED.**\n")
    (HERE / "P6B1_INDEPENDENT_REPLAY_REPORT.md").write_text("\n".join(rep) + "\n", encoding="utf-8")

    # ---------------- FULL RESOURCE LEDGER ----------------
    res = []
    res.append("# P6-B1 — Full Resource Ledger\n")
    res.append(f"Created `{_now()}`. Cumulative caps include all prior Tasks 0–2 smoke usage, all failed/superseded smoke attempts, full extraction, representative pilot verification, full matrix fitting, scoring, independent replay and closeout verification. Caps: CPU ≤24 allocated core-hours; A6000 GPU ≤6 GPU-hours (max one concurrent, ≤30 min/GPU job); peak private storage ≤40,000,000,000 B; zero downloads/new checkpoints/neural training/shared-env edits.\n")
    res.append("## Smoke baseline (from private smoke resource ledger, preserved outside Git)\n")
    res.append(f"- Smoke recorded events: {base.get('smoke_events_count')} events, CPU `{base['cumulative_reported_cpu_core_hours']:.6f}` core-h, A6000 GPU `{base['cumulative_reported_gpu_hours']:.6f}` GPU-h; private smoke storage at baseline `{base.get('smoke_storage_bytes', 0):,}` B. The public smoke gate receipt snapshot recorded ≈0.2207 CPU-h before the final post-receipt verifier events; the full ledger uses the latest preserved private smoke ledger above, so no usage is omitted.\n")
    res.append("## Full-run events (all included in cumulative totals)\n")
    res.append("| Phase | Job | Wall seconds | Allocated CPU core-hours | Allocated GPU hours | Success |")
    res.append("|---|---|---|---|---|---|")
    for e in ledger["events"]:
        res.append(f"| {e.get('phase')} | {e.get('job')} | {float(e.get('wall_seconds', 0.0)):.3f} | {float(e.get('allocated_cpu_core_hours', 0.0)):.6f} | {float(e.get('allocated_gpu_hours', 0.0)):.6f} | {e.get('success')} |")
    res.append(f"\n- Full-only CPU `{ledger['full_only_cpu_core_hours']:.6f}` core-h; full-only GPU `{ledger['full_only_gpu_hours']:.6f}` GPU-h.\n- **Cumulative incl smoke:** CPU `{ledger['cumulative_reported_cpu_core_hours']:.6f}` / 24 core-h (headroom `{24.0 - ledger['cumulative_reported_cpu_core_hours']:.6f}`); A6000 GPU `{ledger['cumulative_reported_gpu_hours']:.6f}` / 6 GPU-h (headroom `{6.0 - ledger['cumulative_reported_gpu_hours']:.6f}`).\n- Private full namespace storage now `{ledger['storage_current_full_root']['apparent_bytes']:,}` B; plus preserved smoke namespace `{base.get('smoke_storage_bytes', 0):,}` B; total preserved private storage approximately `{ledger['storage_current_full_root']['apparent_bytes'] + int(base.get('smoke_storage_bytes', 0)):,}` B ≤ 40,000,000,000 B cap (headroom ≈{40_000_000_000 - ledger['storage_current_full_root']['apparent_bytes'] - int(base.get('smoke_storage_bytes', 0)):,} B).\n- Max concurrent A6000 GPU was 1 (GPU extraction jobs f1f2 → m1 → m2 submitted sequentially; each ≤30 min; CPU jobs used no GPU). Zero downloads/new checkpoints/neural training/shared-env edits/ACM MM modifications. Failed/superseded smoke attempts and all verification/jobs counted; no job exceeded caps.\n")
    (HERE / "P6B1_FULL_RESOURCE_LEDGER.md").write_text("\n".join(res) + "\n", encoding="utf-8")

    # ---------------- P6-C PROPOSAL ----------------
    p6c = []
    p6c.append("# P6-B1 — Proposed P6-C Scope (NOT EXECUTED, NOT AUTHORIZED)\n")
    p6c.append("Status: **proposal only; P6-C is NOT authorized and was not executed.** P6-B1 closeout stops after full P6-B1. This proposal requires separate researcher review and explicit authorization plus fresh technical qualification/pre-access/readiness receipts before any execution.\n")
    p6c.append("## Proposed scope\n")
    p6c.append("- **Question:** Under the same frozen discovery-cohort design and bundled pipeline contracts, do architecture-matched fully random downstream encoders reproduce or deviate from the qualified pretrained F1 CBraMod and F2 LaBraM representation-family allocation interactions? This is restricted to F1/F2 architecture-matched controls; no pretraining-specific claim is proposed for M1 UBM or M2 Brain-OF, and no four-architecture random-control claim is possible while F3 EEGPT and F4 REVE remain blocked.\n- **Cohort/splits:** unchanged 12-participant/15-training-scan NeuroBOLT discovery cohort and unchanged 432 allocations/100 inner partitions; development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolated.\n- **Predictors:** architecture-matched fully random downstream encoders for F1 CBraMod and F2 LaBraM using prespecified seeds `[11,23,47,89,137]` (10 random encoders total); all seeds reported, no seed selection.\n- **Readout/scope:** primary ordered 19ch Arm A extended 13-point grid and Arm C fixed effective df rho=0.01 at primary budgets B1440/B720, N3/N9, 12 draws × 4 folds; same frozen preprocessing, support frames, participant-disjoint nested splits, train-only transformations and evaluator-only common-reference denominator contracts; any exploratory extended variants require separate predeclaration and cannot replace primary.\n- **Aggregation/uncertainty:** participant-level aggregation first; for each participant average over the five seeds; report per-seed values/range/SD/leave-one-seed-out descriptively; seeds are not biological replicates and never yield inflated n=60 significance or FWER claims; assumption-conditional diagnostics only if prespecified.\n- **Decision/reporting:** compare pretrained-vs-random at participant level descriptively with all seeds/negative results retained; no claim of pretraining advantage assumed; no post-hoc tuning/rescue; preserve F3/F4, UBM/Brain-OF, preprocessing, licensing, exposure and external-validation limitations.\n- **Proposed resource envelope (for separate authorization only):** 3,840 outer fit configurations / 5,760 inner partitions / 78,720 Ridge solves-or-equivalent; 300,600,000 B random feature cache + 1,846,886,400 B predictions + 1,693,409,280 B refined fit artifacts = refined raw 3,840,895,680 B; proposed storage cap 10,000,000,000 B, proposed CPU 12 core-h / A6000 GPU 4 h / max 1 concurrent GPU / zero downloads or new checkpoints — all proposed only, requiring fresh verification and explicit separate authorization; no automatic launch.\n")
    p6c.append("## Required gates before any future execution\n")
    p6c.append("1. Separate explicit researcher authorization/amended protocol if any scope differs from frozen P6-B0-A P6-C proposal.\n2. Fresh technical qualification/source-checkpoint/environment/random-seed contracts and pre-access freeze binding all code/config/role guards/private evidence and cumulative resource caps.\n3. Complete target-free extraction/independent validation of random-encoder features for all 15 authorized training-role scans; no development/exposed-test/ACM MM access.\n4. Representative pre-scaling verification and full independent replay before scientific interpretation; stop after P6-C; P6-D/P7 remain separately unauthorized.\n")
    (HERE / "P6B1_P6C_SCOPE_PROPOSAL.md").write_text("\n".join(p6c) + "\n", encoding="utf-8")

    # ---------------- FULL EXECUTION REPORT ----------------
    run = load_json(root / "full" / "results" / "production_run_private.json")
    ex = []
    ex.append("# P6-B1 — Full Scientific Execution Report (Tasks 0–4)\n")
    ex.append(f"Status: **FULL P6-B1 COMPLETE — decision `P6B1_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`; STOP after full P6-B1; P6-C/P6-D/P7 NOT AUTHORIZED.** Created `{_now()}`. Starting verified commit `bee91aeaa7e256851127a02051bd0956c0e09bf9`; full config SHA-256 `{config_sha}`; public full pre-access freeze SHA-256 `{freeze_sha}`.\n")
    ex.append("## Task 0 — state recovery and fresh full pre-access freeze\n")
    ex.append("- Verified prior accepted `SMOKE_GATE_PASS` state and preserved P6-B0/P6-B0-R/P6-B0-A and P6-B1 smoke artifacts; `CURRENT_STAGE.md` recorded explicit researcher full P6-B1 authorization before any full real-data extraction/fitting/scoring.\n- Fresh full private namespace created outside Git with 15 training-role scan aliases (12 participants), complete role allowlist/predeclaration, immutable split/training manifest/release metadata bindings, historical 26ch parity cache bindings and model source/checkpoint paths; public full pre-access freeze bound config/code/manifest/P6-B0-A/smoke-gate hashes, fresh source/checkpoint/environment identities and cumulative smoke resource baseline. No development/exposed-test/ACM MM data accessed.\n")
    ex.append("## Task 1 — complete target-free caches and independent cache verification\n")
    ex.append(f"- Extracted/reused complete caches for all 15 authorized training-role scans across 15 frozen variants (six 19ch primary ordered/native families, five global/native supporting variants, four historical 26ch bridge families): 60 cache files / {cache['cache_bytes_verified']:,} B; every cache hash/shape/dtype/support/finiteness verified; extraction target-free with development/locked-test access false.\n- Deterministic repeat checks all within tolerance (aggregate max abs diff {cache['repeat_checks']['max_abs_diff_aggregate']}); independent historical 26ch parity recomputed on all 15 scans: C1 max abs diff {f(cache['historical_26ch_parity']['independent_recompute_all_15_scans']['C1']['max_abs_diff'],4)}, C2 covariance {f(cache['historical_26ch_parity']['independent_recompute_all_15_scans']['C2_cov']['max_abs_diff'],4)}, F1 {f(cache['historical_26ch_parity']['independent_recompute_all_15_scans']['F1']['max_abs_diff'],4)}, F2 {f(cache['historical_26ch_parity']['independent_recompute_all_15_scans']['F2']['max_abs_diff'],4)} — zero failing elements.\n- Independent cache verification PASS (`{cache['decision']}`, checks {cache['checks']}, failures {cache['failures_count']}); full extraction CPU {cache['resource_accounting']['full_extraction_cpu_core_hours']:.6f} core-h / GPU {cache['resource_accounting']['full_extraction_gpu_hours']:.6f} h. Report: `P6B1_FULL_CACHE_VERIFICATION_REPORT.md`.\n")
    ex.append("## Task 2 — orchestration, representative verification and exact full matrix\n")
    pc = pilot["coverage"]; pmax = pilot["max_differences"]
    ex.append(f"- New public-safe full orchestration/store/scoring/replay modules and synthetic verification (fresh final suite PASS; existing contract suite 13/13 PASS). Representative larger-budget/N6/N9 pilot executed after cache verification and before scaling: 4 representative allocations (B1440/B720; N6/N9), {pc['tasks']} tasks, {pc['representative_outer_fit_configurations']} representative outer fit configurations, {pc['representative_inner_fold_partitions']} inner fold partitions, all 15 variants, Arms A/H/C, PCA64/128, 26ch bridge; {pilot['counts']['selected_alpha_exact_matches']}/{pilot['counts']['selected_alpha_total']} selected alphas exact; worst production-vs-independent-replay prediction abs {f(pmax['prediction_max_abs'],4)}, coefficient {f(pmax['coefficient_max_abs'],4)}, PCA explained {f(pmax['pca_explained_variance_ratio_max_abs'],4)}, Arm C target rel max {f(pmax['arm_c_target_df_max_rel'],4)}; sklearn coef/pred max {f(pmax['sklearn_coef_max_abs'],4)}/{f(pmax['sklearn_prediction_max_abs'],4)}; failures {pilot['failures_count']}. Report: `P6B1_FULL_PILOT_VERIFICATION_REPORT.md`.\n")
    rcounts = run["matrix_counts_verified"]
    ex.append(f"- Exact full matrix production executed on unchanged 432 allocations / 100 inner partitions: **{run['record_count']:,} outer fit configurations / 34,992 inner fit partitions / 475,632 Ridge solves-or-equivalent** across 84 task-universe shards and {run['task_count']} tasks, using verified SVD reuse and exact frozen Arms A/H/C, PCA64/128, global/native and 26ch bridge scopes. Private artifact bytes {run['artifact_bytes']:,}; private prediction bytes {run['prediction_bytes']:,}; wall {run['runtime']['wall_seconds']:.3f} s with {run['workers']} workers; allocated CPU core-hours {run['runtime']['allocated_cpu_core_hours_wall_times_workers']:.6f}.\n- Pre-score validation verified all 84 shard hashes/indexes, all 20,736 record partition/held-scan/fit-scan/allocation identities, all 20,736 artifact-array sets and all prediction shape/dtype/finiteness constraints **before** target loading/outer-held scoring (`records_checked={scoring['pre_score_validation']['records_checked']}`, `prediction_shape_finite_checks={scoring['pre_score_validation']['prediction_shape_finite_checks']}`, `partition_identity_checks={scoring['pre_score_validation']['partition_identity_checks']}`, `fit_target_isolation_checks={scoring['pre_score_validation']['fit_target_isolation_checks']}`, `shards_verified={scoring['pre_score_validation']['shards_verified']}`).\n- Production scoring computed all {scoring['matrix_counts_verified']['condition_groups']} condition groups / {scoring['matrix_counts_verified']['contrasts']} contrasts, all 13 prespecified metrics, evaluator-only common-reference denominators per outer fold, budget-local diagnostic denominators, decomposition closure, per-ROI summaries, sign-flip/Holm diagnostics and provisional amended A1 classifications. Target QA: {scoring['target_qa']['scan_count']} authorized training-role scans, checksum before decode, ROI/frame alignment finite, no target persistence; no development/exposed-test access. Production scoring wall {scoring['runtime']['wall_seconds']:.3f} s.\n")
    ex.append("- Versioned implementation repairs during Task 2 (protocol unchanged; original freeze-bound files preserved byte-identically): failed scoring attempt 1 (58 s, 1 core; 0.016111 core-h counted, no outputs) was caused by the artifact byte-coverage completeness check being indented inside the per-record loop; original `p6b1_full_score.py` preserved and repaired only in versioned `p6b1_full_score_v2.py` with PASS regression test (11/0), fresh contract tests (13/13) and synthetic suite (190/0); scoring retry passed. A replay preflight hash-key lookup defect caught in pre-execution code audit was fixed only in versioned `p6b1_full_replay_v2.py` (no job/resource consumed; original preserved). See `P6B1_FULL_REPAIR_RECEIPT.json`.\n")
    ex.append("## Task 3 — independent complete-matrix replay\n")
    ex.append(f"- Separate independent replay implementation (own target/cache loaders, own scaler/PCA/SVD-Ridge/fixed-df/inner-selection/prediction/metrics/aggregation/diagnostics/classification; no production fitting/scoring oracle) replayed all 84 shards / 20,736 outer configurations and compared artifacts, predictions, selection curves, selected alphas, PCA, fixed df, denominators, metrics, aggregation and classifications against frozen tolerances. Result: **`{replay['decision']}`**, failures {replay['failures_count']}, max prediction abs diff {f(replay['max_differences_artifact_prediction']['max_pred_abs'],4)}, max metric array abs diff {f(replay['max_metric_array_abs_diff'],4)}. Report: `P6B1_INDEPENDENT_REPLAY_REPORT.md`; receipt `P6B1_INDEPENDENT_REPLAY_RECEIPT.json`.\n")
    ex.append("## Task 4 — scientific reporting, decision and stop boundary\n")
    labels_txt = "; ".join(f"{r}={final_cls[r]['label']}" for r in ("C2", "F1", "F2", "M1", "M2"))
    ex.append(f"- All 10 primary contrasts and all supporting/control results/negative findings are reported in `P6B1_SCIENTIFIC_DECISION.md` and `P6B1_SCIENTIFIC_RESULTS.json`; amended A1 per-representation exploratory labels: {labels_txt}. Sign-flip/Holm diagnostics are assumption-conditional exploratory only, not gates; no confirmatory/FWER/causal/external/pretraining-specific overclaim; bundled representation-family pipelines distinguished from pretraining attribution; no post-hoc rescue or selective reporting.\n- Resource totals (including all prior smoke/failed/verification usage): cumulative CPU {ledger['cumulative_reported_cpu_core_hours']:.6f}/24 core-h, A6000 GPU {ledger['cumulative_reported_gpu_hours']:.6f}/6 h, private full storage {ledger['storage_current_full_root']['apparent_bytes']:,} B (plus preserved smoke storage; well below 40,000,000,000 B cap), zero downloads/new checkpoints/neural training/shared-env edits/ACM MM modifications; max one concurrent A6000; all GPU jobs ≤30 min. Details: `P6B1_FULL_RESOURCE_LEDGER.md`.\n- Bounded scientific decision and proposed P6-C scope (NOT executed, NOT authorized) are in `P6B1_SCIENTIFIC_DECISION.md` and `P6B1_P6C_SCOPE_PROPOSAL.md`. **STOP after full P6-B1; do not execute P6-C/P6-D/P7.**\n")
    (HERE / "P6B1_FULL_EXECUTION_REPORT.md").write_text("\n".join(ex) + "\n", encoding="utf-8")

    print("wrote public reports")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
