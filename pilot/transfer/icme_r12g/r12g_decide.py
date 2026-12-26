#!/usr/bin/env python3
"""Assemble ICME-R12G final methodological recommendation from frozen-criteria summaries."""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12g_common as rc  # noqa: E402


def main() -> int:
    t2a = rc.load(HERE / "R12G_T2A_SUMMARY.json")
    t2b = rc.load(HERE / "R12G_T2B_SUMMARY.json")
    t2c = rc.load(HERE / "R12G_T2C_SUMMARY.json")
    t3 = rc.load(HERE / "R12G_T3_SUMMARY.json")
    # 1 fixed-arm analytical / train covariance / strict CV / unlabeled geometry
    fixed_label = ("FIXED_ARM_ANALYTICAL_VALID_WITH_ORACLE_TRUE_COVARIANCE_FIXED_V_DENOMINATOR"
                   if t2a["oracle_fixed_arm_valid"] else
                   "FIXED_ARM_ANALYTICAL_FIXED_V_NOT_VALID")
    train_labels = t2a["training_covariance_labels"]
    train_in = all(v["in_domain_valid"] for v in train_labels.values())
    train_shift = all(v["distribution_shift_valid"] for v in train_labels.values())
    # unlabeled-evaluation-geometry conditional validity: oracle fixed-V fixed arms valid; train covariance estimators may fail
    if t2a["oracle_fixed_arm_valid"] and not train_in:
        unlabeled_label = ("UNLABELED_EVAL_GEOMETRY_CONDITIONAL_VALID_ONLY_FOR_ORACLE_FIXED_ARMS_FIXED_V_"
                           "TRAIN_COVARIANCE_ESTIMATORS_FAILED_IN_DOMAIN")
    elif t2a["unlabeled_eval_geometry_conditional_valid"]:
        unlabeled_label = "UNLABELED_EVAL_GEOMETRY_CONDITIONAL_VALID_FOR_FIXED_V_FIXED_ARMS_NOT_TARGET_FREE"
    else:
        unlabeled_label = "UNLABELED_EVAL_GEOMETRY_CONDITIONALLY_NOT_VALIDATED"
    train_label = ("TRAIN_COV_VALID_ALL_SYNTHETIC" if train_in and train_shift else
                   "TRAIN_COV_VALID_IN_DOMAIN_SHIFT_NOT_VALID" if train_in else
                   "TRAIN_COV_NOT_VALID_IN_DOMAIN")
    strict_labels = t2a["strict_cv_labels"]
    strict_in = all(v["in_domain_valid"] for v in strict_labels.values())
    strict_shift = all(v["distribution_shift_valid"] for v in strict_labels.values())
    strict_label = ("STRICT_TRAINONLY_CV_VALID_ALL_SYNTHETIC" if strict_in and strict_shift else
                    "STRICT_TRAINONLY_CV_VALID_IN_DOMAIN_SHIFT_NOT_VALID" if strict_in else
                    "STRICT_TRAINONLY_CV_NOT_VALID_IN_DOMAIN")
    # 2 surrogate labels per method
    sur = t2b["labels"]
    def method_summary(m):
        return {
            "full_qualified_fixed_and_random_V": bool(sur[m]["full_qualification"]),
            "fixed_arms_only_all_pass_fixed_and_random_V": bool(sur[m].get("fixed_arms_only_all_pass", False)),
            "adaptive_arm_all_pass": bool(sur[m].get("adaptive_arm_all_pass", False)),
            "adaptive_surrogate_valid": bool(sur[m]["adaptive_surrogate_valid"]),
            "random_denominator_valid": bool(sur[m]["random_denominator_valid"]),
            "fixed_v_mode_all_pass": bool(sur[m]["fixed_v_mode_all_pass"]),
            "known_signal_qualified": bool(t2c["labels"][m]["qualified"]),
            "small_cohort_b270_b360": bool(t3["labels"][f"{m}|aggregate"]["b270_and_b360_small_reliable"]),
            "small_cohort_b180_sensitivity": bool(t3["labels"][f"{m}|aggregate"]["b180_sensitivity_reliable"]),
            "failure_cells_n": len(sur[m]["failure_cells"]),
            "failure_cells_sample": sur[m]["failure_cells"][:12],
        }
    ms = {m: method_summary(m) for m in ("parametric", "phase")}
    def qualifies(m):
        return (ms[m]["full_qualified_fixed_and_random_V"] and ms[m]["known_signal_qualified"]
                and ms[m]["small_cohort_b270_b360"])
    qualified = [m for m in ("phase", "parametric") if qualifies(m)]
    primary = qualified[0] if qualified else None
    adaptive_label = ("ADAPTIVE_SURROGATE_VALID_" + "_AND_".join(sorted(m.upper() for m in ("parametric", "phase") if ms[m]["adaptive_surrogate_valid"]))
                      if any(ms[m]["adaptive_surrogate_valid"] for m in ms) else "ADAPTIVE_SURROGATE_NOT_VALID")
    random_label = ("RANDOM_DENOMINATOR_VALID_" + "_AND_".join(sorted(m.upper() for m in ("parametric", "phase") if ms[m]["random_denominator_valid"]))
                    if any(ms[m]["random_denominator_valid"] for m in ms) else
                    ("RANDOM_DENOMINATOR_VALID_FIXED_ARMS_ONLY_" +
                     "_AND_".join(sorted(m.upper() for m in ("parametric", "phase") if ms[m]["fixed_arms_only_all_pass_fixed_and_random_V"])) +
                     ";ADAPTIVE_ARM_NOT_VALID"
                     if any(ms[m]["fixed_arms_only_all_pass_fixed_and_random_V"] for m in ms) else
                     "RANDOM_DENOMINATOR_NOT_VALIDATED"))
    known_label = ("KNOWN_SIGNAL_DISCRIMINATION_VALID_" +
                   "_AND_".join(sorted(m.upper() for m in ("parametric", "phase") if ms[m]["known_signal_qualified"]))
                   if any(ms[m]["known_signal_qualified"] for m in ms) else "KNOWN_SIGNAL_DISCRIMINATION_NOT_VALID")
    small_methods = [m for m in ("phase", "parametric") if ms[m]["small_cohort_b270_b360"]]
    small_label = ("SMALL_COHORT_B270_B360_RELIABLE_" + "_AND_".join(sorted(m.upper() for m in small_methods))
                   if small_methods else "SMALL_COHORT_B270_B360_NOT_RELIABLE")
    unsupported = {
        "methods_not_qualified": [],
        "prohibited_claims": [
            "No claim that fixed-denominator analytical formulas are exact under estimated/random training-derived common-reference V.",
            "No claim that i.i.d. proxy is valid under correlated/heterogeneous/shifted targets.",
            "No claim that adaptive Ridge plug-in fixed-operator moments are exact; Arm A inference requires full inner-CV surrogate refitting.",
            "No claim that strict train-only CV intervals target outer evaluation-participant NMSE; their estimand is inner-CV energy interaction.",
            "No claim that unlabeled-evaluation-geometry diagnostics are target-free or use evaluation outcomes.",
            "No claim that phase surrogates preserve exact linear-edge/autocovariance or nonlinear structure beyond shared-phase spectra/circular ROI covariance.",
            "No claim of causal mediation or neural alignment from any synthetic/ds007216 null rejection.",
            "No use of ds007216 outcomes to tune R12G diagnostic parameters; no new mitigation search.",
            "No R13 execution, no manuscript, no R11G/dataset access, no participant data acquisition.",
        ],
    }
    if not t2a["oracle_fixed_arm_valid"]:
        unsupported["methods_not_qualified"].append("fixed-arm oracle fixed-V criteria failed")
    for m in ("iid_proxy",):
        unsupported["methods_not_qualified"].append("iid_proxy (fixed-arm baseline not valid in-domain/correlated targets)")
    for m in ("ar1_cov_train", "emp_taper_cov_train"):
        if not (train_in and train_shift):
            detail = "failed DGP(s): " + ",".join(
                d for d, ok in t2a["training_covariance_labels"][m]["in_domain_pass_by_dgp"].items() if not ok)
            unsupported["methods_not_qualified"].append(f"{m} ({detail}; distribution_shift_valid={t2a['training_covariance_labels'][m]['distribution_shift_valid']})")
    if not strict_in:
        unsupported["methods_not_qualified"].append("strict train-only CV (in-domain criterion not met; iid zero-error baseline degenerate and participant heterogeneity fails)")
    elif not strict_shift:
        unsupported["methods_not_qualified"].append("strict train-only CV under distribution_shift")
    for m in ("parametric", "phase"):
        if not ms[m]["full_qualified_fixed_and_random_V"]:
            unsupported["methods_not_qualified"].append(f"{m} surrogate full fixed+random-V null qualification")
        if not ms[m]["known_signal_qualified"]:
            unsupported["methods_not_qualified"].append(f"{m} known-signal qualification")
        if not ms[m]["small_cohort_b270_b360"]:
            unsupported["methods_not_qualified"].append(f"{m} B270/B360 small-cohort reliability")
    if primary is None:
        primary_label = "NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC"
        final = "R12G_NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC"
    elif primary == "phase":
        primary_label = "PHASE_RANDOMIZED_FULL_PIPELINE_SURROGATE"
        final = "R12G_PRIMARY_PROSPECTIVE_DIAGNOSTIC_PHASE_RANDOMIZED_FULL_PIPELINE_SURROGATE"
    else:
        primary_label = "PARAMETRIC_COVARIANCE_FULL_PIPELINE_SURROGATE"
        final = "R12G_PRIMARY_PROSPECTIVE_DIAGNOSTIC_PARAMETRIC_COVARIANCE_FULL_PIPELINE_SURROGATE"
    classes = {
        "fixed_arm_analytical_validity": fixed_label,
        "training_covariance_estimation_validity": train_label,
        "strict_train_only_cv_validity": strict_label,
        "unlabeled_evaluation_geometry_conditional_validity": unlabeled_label,
        "adaptive_surrogate_validity": adaptive_label,
        "random_denominator_validity": random_label,
        "known_signal_discrimination": known_label,
        "small_cohort_applicability": small_label,
        "unsupported_methods_and_prohibited_claims": unsupported,
        "primary_prospective_diagnostic": primary_label,
    }
    decision = {
        "schema": "icme-r12g-scientific-decision-v1", "stage": "ICME-R12G",
        "created_utc": rc.now_utc(), "starting_head": rc.STARTING_HEAD,
        "final_decision": final, "classifications": classes,
        "method_assessments": ms,
        "preserved_prior_classifications": {
            "R12NEC": "NOT_SUPPORTED (failed control/preservation preserved)",
            "R12IIDProxy": "RETRO_DIAGNOSTIC_NOT_SUPPORTED (preserved)",
            "R12F_SURROGATE": "SURROGATE_NULL_MISCALIBRATED (preserved; Task1 clarifies criterion mismatch + residual underdispersion)",
            "R12F_shared_manifest": "SHARED_MANIFEST_SENSITIVE (preserved)",
            "R12F_retrospective": "RETRO_OBSERVED_EXCEEDS_SURROGATE_NULL_ARM_A_TOTAL_ENERGY_ONLY_FIXED_ARMS_NO_EXCEEDANCE (preserved, exploratory)",
        },
        "stop_after": "ICME-R12G", "no_manuscript_drafting": True,
        "no_new_mitigation_search": True, "no_r13_execution": True,
        "no_r11g_access": True, "no_new_participant_data": True,
        "prior_artifacts_unchanged": True,
    }
    rc.write_json(HERE / "R12G_SCIENTIFIC_DECISION.json", decision)
    print("Final decision:", final)
    for k, v in classes.items():
        if isinstance(v, dict):
            print(k, "->", v.get("methods_not_qualified"))
        else:
            print(k, "->", v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
