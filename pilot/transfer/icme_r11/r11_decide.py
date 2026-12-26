#!/usr/bin/env python3
"""Apply frozen ICME-R11 classification rules to verified public summaries."""
from __future__ import annotations

import json
import math
import pathlib
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
RHO_GRID = (0.005, 0.01, 0.02, 0.05, 0.10)
EVAL_OFF = (0, 10, 20, 30, 40, 50, 60)
TRAIN_EVAL_OFF = (0, 15, 30, 45, 60)


def load(p):
    return json.loads(pathlib.Path(p).read_text())


def ci_excludes_zero(s):
    ci = s["ci95_t"]
    return bool(ci[0] > 0.0 or ci[1] < 0.0)


def slim(s):
    keys = ("n", "mean", "median", "sd_sample", "min", "max", "ci95_t", "p_two_sided_t",
            "negative_count", "positive_count", "signflip_two_sided_p", "ci95_bootstrap_percentile")
    return {k: s[k] for k in keys if k in s}


def curve_stats(entries, obs):
    means = [float(e["mean"]) for e in entries]
    cis = [list(e["ci95_t"]) for e in entries]
    obs_sign = 1 if obs > 0 else (-1 if obs < 0 else 0)
    same_sign = [i for i, m in enumerate(means) if obs_sign != 0 and m * obs_sign > 0]
    same_sign_sig = [i for i, e in enumerate(entries)
                     if obs_sign != 0 and float(e["mean"]) * obs_sign > 0 and ci_excludes_zero(e)]
    abs_obs = abs(obs)
    max_ratio = max((abs(m) for m in means), default=0.0) / abs_obs if abs_obs > 0 else None
    mean_ratio = (sum(abs(m) for m in means) / len(means)) / abs_obs if abs_obs > 0 and means else None
    return {
        "n_entries": len(entries),
        "obs_mean": obs,
        "entries": entries,
        "max_abs_shifted_mean_ratio_to_obs": max_ratio,
        "mean_abs_shifted_mean_ratio_to_obs": mean_ratio,
        "all_shifted_means_smaller_abs_than_obs": bool(all(abs(m) < abs_obs for m in means)),
        "n_same_sign_as_obs": len(same_sign),
        "n_same_sign_significant": len(same_sign_sig),
        "any_same_sign_significant": bool(same_sign_sig),
        "any_ci_contains_obs": bool(any(ci[0] <= obs <= ci[1] for ci in cis)),
        "min_shifted_mean": min(means) if means else None,
        "max_shifted_mean": max(means) if means else None,
        "range_contains_obs": bool(means and min(means) <= obs <= max(means)),
    }


def main():
    task1 = load(HERE / "R11_TASK1_AUDIT.json")
    sw = load(HERE / "R11_SWEEP_ANALYSIS_SUMMARY.json")["summary"]
    ctrl = load(HERE / "R11_CONTROLS_ANALYSIS_SUMMARY.json")
    ver = load(HERE / "R11_INDEPENDENT_VERIFICATION_RECEIPT.json")

    # 1. Numerical/semantic correctness
    impl_pass = bool(ver.get("status") == "PASS" and int(ver.get("n_failed", 1)) == 0)
    cls1 = "PASS" if impl_pass else "TECHNICALLY_INVALID"

    # 2. Readout-dependent reversal
    pair = task1["paired_A_minus_C"]["I_A_minus_I_C_F1_vs_C1"]
    rho01_match = float(ctrl.get("rho_0.01_matches_R10_ArmC_max_abs", 9e9))
    rho01_contrast = sw["by_rho"]["0.01"]["G"]["F1"]["I_vs_C1"]["common_reference_nmse"]
    r10_c_mean = task1["R10_ds007216_F1_vs_C1"]["C"]["mean"]
    rho_contrasts = {}
    for rho in RHO_GRID:
        rk = f"{rho:g}"
        e = sw["by_rho"][rk]["G"]["F1"]["I_vs_C1"]["common_reference_nmse"]
        rho_contrasts[rk] = {"mean": e["mean"], "ci95_t": e["ci95_t"],
                             "p_two_sided_t": e["p_two_sided_t"],
                             "signflip_two_sided_p": e.get("signflip_two_sided_p")}
    pair_ok = bool(pair["mean"] > 0 and pair["ci95_t"][0] > 0)
    rho01_preserves = bool(rho01_match <= 1e-7 and rho01_contrast["mean"] < 0 and
                           abs(rho01_contrast["mean"] - r10_c_mean) <= 1e-6)
    if pair_ok and rho01_preserves:
        cls2 = "READOUT_DEPENDENCE_SUPPORTED"
    elif pair_ok:
        cls2 = "INCONCLUSIVE"
    else:
        cls2 = "NOT_SUPPORTED"
    cls2_detail = {
        "label": cls2,
        "paired_A_minus_C_F1_vs_C1": slim(pair),
        "paired_positive_and_ci_excludes_zero": pair_ok,
        "R10_ArmC_F1_vs_C1_mean": r10_c_mean,
        "R11_rho_0.01_F1_vs_C1": rho01_contrast,
        "R11_rho0.01_matches_R10_ArmC_max_abs": rho01_match,
        "fixed_df_rho_sweep_contrasts": rho_contrasts,
        "all_rho_means_same_sign": len({math.copysign(1.0, v["mean"]) for v in rho_contrasts.values()}) == 1,
        "all_rho_same_sign_as_ArmA_observed_positive": all(v["mean"] > 0 for v in rho_contrasts.values()),
    }

    # 3. Absolute predictive validity
    abs_cells = {}
    abs_any_evidence = False
    abs_all_supported = True
    for readout in ("ArmA_R10", "fixed_rho0.01"):
        cells = ctrl["null_predictors_real_targets"]["comparisons"][readout]
        for key in ("C1_N3", "C1_N9", "F1_N3", "F1_N9"):
            ent = cells[key]
            cond = ent["condition"]
            dz = ent["diff_vs_zero_null"]; dm = ent["diff_vs_train_mean_null"]
            crit = {
                "mean_lt_1": bool(cond["mean"] < 1.0),
                "ci95_upper_lt_1": bool(cond["ci95_t"][1] < 1.0),
                "beats_zero_null_mean_lt_0_ci_upper_lt_0": bool(dz["mean"] < 0.0 and dz["ci95_t"][1] < 0.0),
                "beats_train_mean_null_mean_lt_0_ci_upper_lt_0": bool(dm["mean"] < 0.0 and dm["ci95_t"][1] < 0.0),
            }
            full = all(crit.values())
            abs_cells[f"{readout}::{key}"] = {"condition": slim(cond), "diff_vs_zero_null": slim(dz),
                                              "diff_vs_train_mean_null": slim(dm), "criteria": crit,
                                              "all_criteria_pass": full}
            abs_all_supported &= full
            abs_any_evidence |= bool(crit["mean_lt_1"] or crit["beats_zero_null_mean_lt_0_ci_upper_lt_0"] or
                                     crit["beats_train_mean_null_mean_lt_0_ci_upper_lt_0"] or
                                     dz["mean"] < 0.0 or dm["mean"] < 0.0)
    if abs_all_supported:
        cls3 = "SUPPORTED"
    elif abs_any_evidence:
        cls3 = "INCONCLUSIVE"
    else:
        cls3 = "NOT_SUPPORTED"
    cls3_detail = {"label": cls3, "cells": abs_cells,
                   "note": "All 8 readout/representation/N3-N9 cells must satisfy mean<1, 95% CI upper<1, and paired superiority over both zero and training-mean nulls with 95% CI upper<0 for SUPPORTED."}

    # 4. Temporal specificity / synthetic null
    obs_primary = float(task1["R10_ds007216_F1_vs_C1"]["A"]["mean"])
    null_e = ctrl["synthetic_null"]["distributions"]["A"]["I_vs_C1:F1"]["common_reference_nmse"]
    null_means = [float(x) for x in null_e["null_draw_means"]]
    q025 = float(null_e["null_q025"]); q975 = float(null_e["null_q975"])
    outside95 = bool(obs_primary < q025 or obs_primary > q975)
    emp_add = float(null_e["empirical_two_sided_p"])
    raw_p = float(sum(abs(x) >= abs(obs_primary) for x in null_means) / len(null_means))
    # control curves
    def sw_curve(block, axes, arm):
        out = []
        for ax in axes:
            e = ctrl[block]["summary"][str(ax)][arm]["F1"]["I_vs_C1"]["common_reference_nmse"]
            out.append({"axis": ax, **slim(e)})
        return out
    es_all = sw_curve("eval_shift", EVAL_OFF, "A")
    es_shift = [x for x in es_all if x["axis"] != 0]
    te_all = sw_curve("train_eval_refit", TRAIN_EVAL_OFF, "A")
    te_shift = [x for x in te_all if x["axis"] != 0]
    ps_draws = []
    for d in range(5):
        e = ctrl["participant_specific_offsets"]["summary"][str(d)]["I_vs_C1:F1"]["common_reference_nmse"]
        ps_draws.append({"draw": d, **slim(e)})
    es_stats = curve_stats(es_shift, obs_primary)
    te_stats = curve_stats(te_shift, obs_primary)
    ps_stats = curve_stats(ps_draws, obs_primary)
    for st in (es_stats, te_stats, ps_stats):
        st["does_not_reproduce_aligned_association"] = bool(
            st["n_same_sign_significant"] == 0 and
            (st["mean_abs_shifted_mean_ratio_to_obs"] is not None and
             st["mean_abs_shifted_mean_ratio_to_obs"] < 1.0))
    controls_do_not_reproduce = bool(all(s["does_not_reproduce_aligned_association"]
                                         for s in (es_stats, te_stats, ps_stats)))
    attenuated = bool(all((s["mean_abs_shifted_mean_ratio_to_obs"] is not None and
                           s["mean_abs_shifted_mean_ratio_to_obs"] < 1.0)
                          for s in (es_stats, te_stats, ps_stats)))
    literal_emp_p_ok = bool(emp_add <= 0.05)
    if outside95 and literal_emp_p_ok and controls_do_not_reproduce:
        cls4 = "SUPPORTED"
    elif (not outside95) or (not controls_do_not_reproduce):
        cls4 = "ESTIMATION_VARIANCE_OR_NONSPECIFIC"
    else:
        cls4 = "INCONCLUSIVE"
    cls4_detail = {
        "label": cls4,
        "observed_primary_ArmA_mean": obs_primary,
        "synthetic_null_primary": {
            "null_draw_means": null_means,
            "null_mean": null_e["null_mean"], "null_sd": null_e["null_sd"],
            "null_q025": q025, "null_q975": q975,
            "outside_95_interval": outside95,
            "empirical_add_one_p": emp_add,
            "literal_protocol_p_le_0.05": literal_emp_p_ok,
            "raw_tail_frequency_p": raw_p,
            "n_null_draws_p_lt_0.05": null_e["n_null_draws_p_lt_0.05"],
            "n_null_draws_positive": null_e["n_null_draws_positive"],
            "n_null_draws_negative": null_e["n_null_draws_negative"],
            "add_one_resolution_floor": 1.0 / (len(null_means) + 1.0),
        },
        "eval_shift_ArmA_curve": sw_curve("eval_shift", EVAL_OFF, "A"),
        "eval_shift_ArmC_curve": sw_curve("eval_shift", EVAL_OFF, "C_rho0.01"),
        "eval_shift_shifted_stats": es_stats,
        "train_eval_ArmA_curve": te_all,
        "train_eval_shifted_stats": te_stats,
        "participant_specific_shift_draws": ps_draws,
        "participant_specific_shift_stats": ps_stats,
        "controls_do_not_reproduce_aligned_association": controls_do_not_reproduce,
        "controls_attenuate_mean_abs": attenuated,
        "operationalization": "A control family is counted as not reproducing the aligned association when no shifted condition (excluding anchor K=0) has the observed sign with a 95% t CI excluding zero AND mean |shifted mean|/|observed mean| < 1.0. Protocol-literal add-one p<=0.05 is reported separately; with 10 null draws its floor is 1/11.",
    }

    # 5. Estimation variance vs predictive explanation
    obs = ctrl["readout_difference_A_minus_C"]["F1"]
    en = obs["decomp_energy_nmse"]["I_A"]
    al = obs["decomp_alignment_nmse"]["I_A"]
    align_same_sign = bool(al["mean"] * obs_primary > 0)
    align_ci_excl = bool(ci_excludes_zero(al))
    null_overlap = bool(null_means and min(null_means) <= obs_primary <= max(null_means))
    shift_ci_overlap = bool(es_stats["any_ci_contains_obs"] or te_stats["any_ci_contains_obs"] or
                            ps_stats["any_ci_contains_obs"])
    shift_range_overlap = bool(es_stats["range_contains_obs"] or te_stats["range_contains_obs"] or
                               ps_stats["range_contains_obs"])
    shift_overlap = bool(shift_ci_overlap or shift_range_overlap)
    both_overlap = bool(null_overlap and shift_overlap)
    if align_same_sign and align_ci_excl and both_overlap:
        cls5 = "ALIGNMENT_SUPPORTED"
    else:
        cls5 = "ESTIMATION_VARIANCE_DOMINATED_OR_INCONCLUSIVE"
    cls5_detail = {
        "label": cls5,
        "interaction_common_reference_nmse_ArmA": obs["I_A"],
        "interaction_energy_component": en,
        "interaction_alignment_component": al,
        "component_sum_equals_interaction": bool(abs((en["mean"] + al["mean"]) - obs["I_A"]["mean"]) <= 1e-12),
        "alignment_same_sign_as_interaction": align_same_sign,
        "alignment_ci95_excludes_zero": align_ci_excl,
        "synthetic_null_overlaps_observed_range": null_overlap,
        "shift_controls_overlap_observed_ci": shift_ci_overlap,
        "shift_controls_overlap_observed_range": shift_range_overlap,
        "both_null_and_shift_overlap": both_overlap,
        "readout_A_minus_C_decomposition": {
            "common_reference_nmse": {k: slim(v) for k, v in obs.items() if isinstance(v, dict) and "mean" in v},
        },
    }

    # 6. Pretraining attribution corrected semantics (primary Arm A)
    pr = ctrl["pretraining_attribution_R10_ArmA_corrected"]["common_reference_nmse"]
    fam_details = {}
    labels = []
    for fam_name, key in (("F1_vs_R1", "F1_vs_R1"), ("F2_vs_R2", "F2_vs_R2")):
        inf = pr[key]["inference"]; hp = float(pr[key]["holm_p_two_sided_family2"])
        if inf["mean"] > 0 and inf["ci95_t"][0] > 0 and hp < 0.05:
            lab = "SUPPORTED_POSITIVE"
        elif inf["mean"] < 0 and inf["ci95_t"][1] < 0 and hp < 0.05:
            lab = "CONTRADICTORY_OPPOSITE_DIRECTION"
        else:
            lab = "INCONCLUSIVE"
        labels.append((fam_name, lab))
        fam_details[fam_name] = {"inference": slim(inf), "holm_p_two_sided_family2": hp, "label": lab}
    if any(lab == "CONTRADICTORY_OPPOSITE_DIRECTION" for _, lab in labels):
        cls6 = "CONTRADICTORY"
    elif all(lab == "SUPPORTED_POSITIVE" for _, lab in labels):
        cls6 = "SUPPORTED"
    else:
        cls6 = "INCONCLUSIVE"
    cls6_detail = {
        "label": cls6,
        "corrected_semantics": "J_G = G_pretrained - mean_seed G_random; J_G > 0 means pretrained has greater N9/diversity gain than matched random",
        "primary_ArmA_common_reference_nmse": fam_details,
        "across_metrics_ArmA": {k: {kk: slim(vv["inference"]) for kk, vv in v.items() if isinstance(vv, dict) and "inference" in vv}
                                for k, v in ctrl["pretraining_attribution_R10_ArmA_corrected"].items()},
        "across_rho_common_reference_nmse": {
            f"{rho:g}": {arch: slim(sw["by_rho"][f"{rho:g}"]["J"][arch]["common_reference_nmse"])
                         for arch in ("F1", "F2")} for rho in RHO_GRID},
    }

    # 7. Methodological / ICME viability
    rho01_mean = rho01_contrast["mean"]
    all_rho_same_sign = len({math.copysign(1.0, v["mean"]) for v in rho_contrasts.values()}) == 1
    all_rho_same_sign_as_ArmA_positive = all(v["mean"] > 0 for v in rho_contrasts.values())
    positive_claim = bool(cls3 == "SUPPORTED" and cls4 == "SUPPORTED" and all_rho_same_sign_as_ArmA_positive)
    warning_established = bool(cls2 == "READOUT_DEPENDENCE_SUPPORTED" or
                               cls4 == "ESTIMATION_VARIANCE_OR_NONSPECIFIC" or
                               cls5 == "ESTIMATION_VARIANCE_DOMINATED_OR_INCONCLUSIVE" or
                               not all_rho_same_sign_as_ArmA_positive)
    if positive_claim:
        cls7 = "VIABLE_POSITIVE_REPLICATION_CLAIM"
    elif warning_established:
        cls7 = "VIABLE_METHODOLOGICAL_WARNING_PAPER"
    else:
        cls7 = "NOT_VIABLE"
    cls7_detail = {"label": cls7, "readout_robust_same_sign_as_observed_positive": all_rho_same_sign_as_ArmA_positive,
                   "all_rho_means_same_sign_among_themselves": all_rho_same_sign,
                   "absolute_validity_label": cls3, "temporal_specificity_label": cls4,
                   "readout_dependence_label": cls2, "estimation_decomposition_label": cls5}

    decision = {
        "schema": "icme-r11-scientific-decision-v1", "stage": "ICME-R11",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "starting_head": "2dc07b088c270f14a543bfa918c0cc53ed22fe08",
        "retrospective_exploratory": True,
        "frozen_r10_results_preserved": True,
        "independent_verification": {"status": ver.get("status"), "n_checks": ver.get("n_checks"),
                                     "n_passed": ver.get("n_passed"), "n_failed": ver.get("n_failed")},
        "classifications": {
            "numerical_semantic_correctness": cls1,
            "readout_dependent_reversal": cls2,
            "absolute_predictive_validity": cls3,
            "temporal_specificity": cls4,
            "estimation_variance_vs_prediction": cls5,
            "pretraining_attribution_corrected": cls6,
            "ICME_viability": cls7,
        },
        "evidence": {
            "readout_dependent_reversal": cls2_detail,
            "absolute_predictive_validity": cls3_detail,
            "temporal_specificity": cls4_detail,
            "estimation_variance_vs_prediction": cls5_detail,
            "pretraining_attribution_corrected": cls6_detail,
            "ICME_viability": cls7_detail,
        },
        "disclosed_limitations": [
            "Retrospective/exploratory conditional on frozen R10 ds007216 B360 caches/allocations (n=13 evaluation participants; 10 training universes x 12 draws).",
            "Known-signal protocol prose says signal RMS equals noise RMS while frozen config/engine executed signal RMS = 2x noise RMS; positive-control sanity only, disclosed in R11_TECHNICAL_NOTES.md.",
            "Synthetic null has 10 draws; protocol-literal add-one empirical two-sided p has floor 1/11>0.05. Both add-one and raw-tail frequency are reported.",
            "No new datasets, participant payload, downloads, checkpoints, architectures, GPU work or ACM MM access; no R12/manuscript drafting.",
            "R10 frozen classifications/sign interpretations preserved; additive R11 semantic correction only.",
        ],
    }
    (HERE / "R11_SCIENTIFIC_DECISION.json").write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"classifications": decision["classifications"],
                      "readout_dep_pair": slim(pair),
                      "rho01_contrast": rho01_contrast,
                      "abs_summary": {k: v["criteria"] for k, v in cls3_detail["cells"].items()},
                      "temporal_null": cls4_detail["synthetic_null_primary"],
                      "controls_do_not_reproduce": controls_do_not_reproduce,
                      "align": {"I_A": obs["I_A"], "energy": en, "alignment": al,
                                "both_overlap": both_overlap, "null_overlap": null_overlap,
                                "shift_overlap": shift_overlap},
                      "pretrain": fam_details}, indent=2))


if __name__ == "__main__":
    main()
