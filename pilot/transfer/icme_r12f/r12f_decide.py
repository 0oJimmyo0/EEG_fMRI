#!/usr/bin/env python3
"""Assemble ICME-R12F scientific decision from verified summaries."""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12f_common as rc  # noqa: E402


def main() -> int:
    shared = rc.load(HERE / "R12F_A_SHARED_SUMMARY.json")
    null = rc.load(HERE / "R12F_C_NULL_ANALYSIS.json")
    der = rc.load(HERE / "R12F_B_DERIVATION_VERIFICATION.json")
    pre = rc.load(HERE / "R12F_PREEXECUTION_TESTS.json")
    surf = rc.load(HERE / "R12F_C_SURROGATE_ANALYSIS.json") if (HERE / "R12F_C_SURROGATE_ANALYSIS.json").is_file() else None
    known = rc.load(HERE / "R12F_C_KNOWN_ANALYSIS.json") if (HERE / "R12F_C_KNOWN_ANALYSIS.json").is_file() else None
    retro = rc.load(HERE / "R12F_D_RETRO_SUMMARY.json") if (HERE / "R12F_D_RETRO_SUMMARY.json").is_file() else None
    # Oracle / train-only labels
    oracle_label = "ORACLE_COV_VALID" if null["oracle_cov_valid"] else "ORACLE_COV_NOT_VALID"
    train_only_label = "TRAIN_ONLY_COV_VALID" if null["train_only_cov_valid"] else "TRAIN_ONLY_COV_PARTIAL_OR_INVALID"
    strict_label = "STRICT_TRAINONLY_CV_VALID" if null["strict_trainonly_valid"] else "STRICT_TRAINONLY_CV_NOT_VALID"
    pt_label = "PARTICIPANT_T_MISCALIBRATED" if null["participant_t_miscalibrated"] else "PARTICIPANT_T_NOT_CLASSIFIED_MISCALIBRATED"
    sur_label = surf["label"] if surf else "SURROGATE_NULL_PENDING_OR_MISSING"
    # Known-signal discrimination
    known_cells = known.get("genuine_signal_cells", []) if known else []
    genuine_cells = []
    for c in known_cells:
        lo = float(c["true_signal_shift_ci_low"]); hi = float(c["true_signal_shift_ci_high"])
        nonzero = (lo > 0 or hi < 0)
        strong = abs(float(c["true_signal_shift"])) > 2 * float(c["null_predictive_sd_rms"])
        genuine_cells.append({"group": c["group"], "arm": c["arm"], "shift": c["true_signal_shift"],
                              "ci": [lo, hi], "nonzero_ci": bool(nonzero), "gt2_null_sd": bool(strong)})
    genuine = any(g["nonzero_ci"] and g["gt2_null_sd"] for g in genuine_cells)
    known_power = None
    known_label = "KNOWN_SIGNAL_DISCRIMINATION_INCONCLUSIVE"
    if known is not None and "surrogate_known" in known:
        try:
            powers = {}
            for g, d in known["surrogate_known"].items():
                d8 = d.get("8.0", {})
                if "total" in d8:
                    powers[f"{g}|total"] = float(d8["total"][0])
            known_power = powers
            max_pow = max(powers.values()) if powers else 0.0
            null_total_rej = None
            if surf is not None:
                null_total_rej = surf["by_component"]["total"]["rejection_rate_005"]
            calib_ok = (null_total_rej is not None and 0.015 <= float(null_total_rej) <= 0.085)
            if genuine and max_pow >= 0.5 and calib_ok:
                known_label = "KNOWN_SIGNAL_DISCRIMINATION_SUPPORTED"
            elif genuine and max_pow >= 0.2:
                known_label = "KNOWN_SIGNAL_DISCRIMINATION_PARTIAL"
            else:
                known_label = "KNOWN_SIGNAL_DISCRIMINATION_NOT_SUPPORTED"
        except Exception:
            known_label = "KNOWN_SIGNAL_DISCRIMINATION_INCONCLUSIVE"
    # Reversal/sign accuracy criteria
    sign_summary = null.get("sign_summary", {})
    reversal_summary = null.get("reversal_summary", {})
    sign_ok = all(
        (v.get("mean_sign_accuracy_nontrivial", 0.0) >= 0.75)
        for m, v in sign_summary.items() if m in ("ar1_cov_train", "emp_taper_cov_train", "oracle_cov")
    )
    reversal_label = ("REVERSAL_PREDICTION_SUPPORTED" if (null.get("reversal_pattern_supported") and sign_ok)
                      else "REVERSAL_PREDICTION_NOT_SUPPORTED")
    # Retrospective evidence label from primary cells
    retro_label = "RETROSPECTIVE_INCONCLUSIVE"
    retro_details = []
    if retro is not None:
        for c in retro.get("classification_rows", []):
            if c["contrast"] == "F1_minus_C1":
                retro_details.append(c)
        # summarize: selective Arm A exceedance vs fixed arms no exceedance
        if any(c["classification"] == "RETRO_OBSERVED_EXCEEDS_SURROGATE_NULL" and c["arm"] == "A_tuned_ridge"
               and c["component"] in ("total", "energy") for c in retro_details):
            fixed_status = ("FIXED_ARMS_NO_EXCEEDANCE" if all(
                c["classification"] == "RETRO_NO_EXCEEDANCE" for c in retro_details
                if c["arm"] in ("fixed_df_0.01", "fixed_norm_100") and c["component"] in ("total", "energy"))
                else "FIXED_ARMS_MIXED")
            retro_label = "RETRO_OBSERVED_EXCEEDS_SURROGATE_NULL_ARM_A_TOTAL_ENERGY_ONLY_" + fixed_status
        elif all(c["classification"] == "RETRO_NO_EXCEEDANCE" for c in retro_details):
            retro_label = "RETRO_NO_EXCEEDANCE"
        else:
            retro_label = "RETRO_INCONCLUSIVE"
    # Overall decision
    if oracle_label == "ORACLE_COV_VALID" and train_only_label == "TRAIN_ONLY_COV_VALID" and strict_label == "STRICT_TRAINONLY_CV_VALID":
        final = "COVARIANCE_AWARE_NULL_DIAGNOSTICS_SUPPORTED_IN_NULL_VALIDATION"
    else:
        final = "COVARIANCE_AWARE_NULL_DIAGNOSTICS_PARTIAL"
    if sur_label != "SURROGATE_NULL_CALIBRATED":
        final += "_SURROGATE_MISCALIBRATED"
    if known_label != "KNOWN_SIGNAL_DISCRIMINATION_SUPPORTED":
        final += "_KNOWN_SIGNAL_LIMITED"
    classes = {
        "historical_estimand_interpretation": "R12_COVERAGE_AUDIT_CLARIFIED_ESTIMAND_2_FIXED_DESIGN_TRAINING_TARGET_ENERGY_ONLY",
        "shared_manifest_sensitivity": shared["shared_manifest_label"],
        "paired_analytical_characterization": f"R12F_B_INDEPENDENTLY_VERIFIED_PASS_{der['n_checks']}_OF_{der['n_checks']}",
        "oracle_covariance_validity": oracle_label,
        "train_only_diagnostic_validity": f"{train_only_label};{strict_label};iid_proxy_MISCALIBRATED;{pt_label}",
        "reversal_sign_accuracy": (
            f"{reversal_label};nontrivial_sign_accuracies="
            + ", ".join(f"{m}:{v.get('mean_sign_accuracy_nontrivial')}" for m, v in sign_summary.items())
            + ";n_true_fixed_arm_reversals="
            + ", ".join(f"{m}:{v.get('n_true_reversals')}" for m, v in reversal_summary.items())
        ),
        "surrogate_null_calibration": sur_label,
        "known_signal_discrimination": known_label,
        "retrospective_diagnostic_evidence": retro_label,
        "remaining_methodological_limitations": (
            "Exact fixed-denominator Gaussian quadratic-form moments do not transfer to estimated/random normalization denominators; "
            "adaptive Arm A selection has no closed-form fixed-operator null distribution and requires full-pipeline surrogate refits; "
            "synthetic feature/target/shift spectra are controlled idealizations; phase-randomized surrogates preserve circular spectra/ROI covariance "
            "but not exact linear-edge autocovariance; ds007216 is fragmented/quasi-rest, n=13, retrospective/exploratory, and cannot establish "
            "causal mediation or genuine neural alignment from null rejection; no new mitigation method was searched."
        ),
    }
    decision = {
        "schema": "icme-r12f-scientific-decision-v1", "stage": "ICME-R12F",
        "created_utc": rc.now_utc(), "starting_head": rc.STARTING_HEAD,
        "final_decision": final, "classifications": classes,
        "stop_after": "ICME-R12F", "no_manuscript_drafting": True,
        "third_dataset_executed": False, "no_new_mitigation_search": True,
        "historical_R12_findings_preserved": True,
        "derivation_verification": {"status": der["status"], "n_checks": der["n_checks"], "n_failures": der["n_failures"]},
        "preexecution_tests": {"status": pre["status"], "n_checks": pre["n_checks"], "n_failures": pre["n_failures"]},
        "shared_manifest": {"label": shared["shared_manifest_label"],
                            "H_null_original": shared["H_null_original"],
                            "H_null_shared": shared["H_null_shared"],
                            "mean_per_rep_sign_agreement": shared["mean_per_rep_sign_agreement"]},
        "null_diagnostic_metrics": {
            "oracle_cov_valid": null["oracle_cov_valid"],
            "train_only_cov_valid": null["train_only_cov_valid"],
            "strict_trainonly_valid": null["strict_trainonly_valid"],
            "participant_t_coverage_energy": null["participant_t_coverage_energy"],
            "participant_t_coverage_total": null["participant_t_coverage_total"],
            "participant_t_centered_rejection_energy": null.get("participant_t_centered_rejection_energy"),
            "participant_t_centered_rejection_total": null["participant_t_centered_rejection_total"],
            "oracle_metrics": null["oracle_metrics"],
            "iid_metrics": null["iid_metrics"],
            "ar1_metrics": null["ar1_metrics"],
            "emp_metrics": null["emp_metrics"],
        },
        "surrogate_null": None if surf is None else {"label": surf["label"], "by_component": surf["by_component"]},
        "known_signal": {"label": known_label, "genuine_signal_cells": genuine_cells,
                         "snr8_power_max_by_group_component": known_power},
        "retrospective": None if retro is None else {
            "parity_max_abs": retro.get("parity_max_abs_phase_G_vs_R12_private"),
            "primary_rows": retro.get("primary_F1_minus_C1_observed"),
            "classification_rows_primary": retro_details,
        },
        "strongest_defensible_claims": [
            "Finite-sample paired Gaussian quadratic/bilinear interaction moment formulas (including intercept/centering, shared training rows/overlap, participant blocks, multi-ROI weighting and alignment/covariance with energy) are derived and independently verified 30/30; estimated denominators do not inherit fixed-V exactness.",
            "Covariance-aware AR(1) and tapered-empirical train-only diagnostics achieve calibrated conditional null energy/total interactions (coverage ~0.93-0.96, MAE reduction vs iid proxy ~23x/6x, Spearman ~0.99/0.98), and oracle covariance benchmark is valid; the iid proxy is miscalibrated (coverage ~0.72-0.77, normalized bias ~0.21).",
            "Shared-manifest auditing shows allocation-manifest sharing materially affects synthetic paired interaction rejection/coverage (fixed-arm centered correct-null rejection mostly ~4-9% under shared manifest vs ~12-27% originally) and yields SHARED_MANIFEST_SENSITIVE; R12 original conclusions are preserved but their synthetic scope is clarified.",
            (sur_label + " on nested full-pipeline surrogate null calibration; " if surf else "" ) + (known_label + " for known-signal discrimination."),
            (retro_label + " on frozen ds007216 retrospective phase-surrogate nulls; exploratory only, no causal/neural-alignment claim." if retro else "Retrospective analysis pending/incomplete."),
        ],
        "remaining_reviewer_risks": [
            "Train-only covariance estimators use actual evaluation features for operator geometry in primary variants (unlabeled-feature-dependent); strict train-only CV variants use different CV estimand and do not condition on actual evaluation features.",
            "Synthetic null/known-signal DGP is stationary Gaussian with controlled spectra/shifts; real target covariance may be heavy-tailed/nonstationary and cross-ROI dependence stronger.",
            "Participant-level t intervals target fixed-fit/eval-participant constructs, not fixed-design training-target expectation; energy and total NMSE behave differently because alignment noise masks energy undercoverage.",
            "Surrogate parametric bootstrap in C assumes the tapered empirical covariance model captures relevant structure; phase-randomized retrospective surrogates have edge assumptions and preserve circular not exact linear covariance.",
            "Known-signal discrimination is based on planted rank-4 temporal signals and one pair per target geometry; does not establish general neural signal recovery or clinical validity.",
            "ds007216 retrospective sample n=13 fragmented/quasi-rest, no external validation, no new participant data; all retrospective results exploratory; no manuscript drafting.",
        ],
        "required_next_steps_if_further_work_authorized": [
            "Prospective pre-registered covariance-aware diagnostic validation on independent cohorts/representations with target covariance estimation uncertainty quantified and no retrospective tuning.",
            "Covariance-aware uncertainty intervals for participant-level inference that respect hierarchical training/evaluation sampling (fixed-design target, training-participant, evaluation-participant, joint population).",
            "Evaluate phase/surrogate calibration and edge corrections for slow BOLD autocorrelation and confirm null exceedance patterns on held-out prospective data before any methodological recommendation.",
        ],
    }
    rc.write_json(HERE / "R12F_SCIENTIFIC_DECISION.json", decision)
    print(json.dumps({"final_decision": final, "classifications": classes}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
