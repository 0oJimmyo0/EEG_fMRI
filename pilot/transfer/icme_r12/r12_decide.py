#!/usr/bin/env python3
"""Assemble ICME-R12 scientific decision from verified summaries."""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12_common as rc  # noqa: E402


def main() -> int:
    syn = rc.load(HERE / "R12C_SYNTHETIC_SUMMARY.json")
    ret = rc.load(HERE / "R12E_RETROSPECTIVE_SUMMARY.json")
    der = rc.load(HERE / "R12B_DERIVATION_VERIFICATION.json")
    pre = rc.load(HERE / "R12_PRE_FREEZE_SYNTHETIC_TESTS.json")
    cov = rc.load(HERE / "R12C_COVERAGE_FIXTURE.json")
    syn_label = syn["synthetic_decision_label"]
    retro_label = ret["retrospective_diagnostic_label"]
    real_ctrl = ret["real_control_effect"]
    # Final classification is explicit and descriptive; no post-outcome tuning.
    if syn_label == "MITIGATION_SUPPORTED":
        final_class = "GENUINE_MECHANISM_AND_MITIGATION_SUPPORTED"
        strongest = ("Train-only prediction-energy diagnostic is validated in synthetic nulls; "
                     "null-energy-calibrated Ridge reduces misleading allocation interactions while preserving known-signal prediction.")
    elif syn_label == "NULL_CONTROL_TRADEOFF":
        final_class = "MECHANISM_DIAGNOSTIC_SUPPORTED_NULL_CONTROL_TRADEOFF"
        strongest = ("Representation geometry and readout complexity produce systematic null prediction-energy allocation/interaction effects; "
                     "matched effective df does not guarantee matched prediction energy; null-energy control reduces null interactions but trades off known-signal prediction.")
    elif syn_label == "DIAGNOSTIC_VALID_BUT_CONTROL_INSUFFICIENT":
        final_class = "MECHANISM_DIAGNOSTIC_SUPPORTED_CONTROL_INSUFFICIENT"
        strongest = ("Conditional null prediction-energy mechanism and matched-df non-identifiability are established analytically and synthetically; "
                     "the tested train-only energy-budget control did not satisfy the predeclared null-reduction criteria.")
    else:
        final_class = "PREDICTION_ENERGY_THEORY_ESTABLISHED_CONTROL_AND_RETROSPECTIVE_IID_PROXY_NOT_SUPPORTED"
        strongest = ("Finite-sample conditional prediction-energy identities, matched-effective-df counterexamples and i.i.d.-null analytic validation are established, "
                     "but the predeclared null-reduction and known-signal preservation criteria for the train-only energy-budget control, the pooled train-only diagnostic rank criterion, and the retrospective i.i.d.-proxy diagnostic criteria were not met.")
    decision = {
        "schema": "icme-r12-scientific-decision-v1",
        "stage": "ICME-R12",
        "created_utc": rc.now_utc(),
        "starting_head": rc.STARTING_HEAD,
        "final_decision": final_class,
        "stop_after": "ICME-R12",
        "no_manuscript_drafting": True,
        "third_dataset_executed": False,
        "numerical_correctness": {
            "R12B_derivations": {"status": der["status"], "n_checks": der["n_checks"], "n_failures": der["n_failures"]},
            "pre_freeze_tests": {"status": pre["status"], "n_checks": pre["n_checks"], "n_failures": pre["n_failures"]},
        },
        "synthetic_mechanism_classification": syn_label,
        "retrospective_diagnostic_classification": retro_label,
        "real_ds007216_control_effect": real_ctrl,
        "key_quantitative_results": {
            "R12B_matched_df_counterexample_relative_energy_gap": der["fixtures"]["matched_df_counterexample"]["relative_energy_gap"],
            "R12B_matched_df_eval_alignment_ratio": der["fixtures"]["matched_df_counterexample"]["eval_alignment_ratio"],
            "R12C_iid_analytic_pass_fraction": syn["diagnostic_validation"]["iid_analytic_pass_fraction"],
            "R12C_diagnostic_spearman_K_train_observed": syn["diagnostic_validation"]["spearman_K_train_vs_observed_energy_fixed_arms_all_null"],
            "R12C_diagnostic_spearman_K_exact_observed": syn["diagnostic_validation"]["spearman_K_exact_vs_observed_energy_fixed_arms_all_null"],
            "R12C_diagnostic_spearman_iid_cells_descriptive": syn["diagnostic_validation"].get("spearman_K_train_iid_cells_descriptive"),
            "R12C_correlated_target_temporal_ratio_median": syn["diagnostic_validation"]["correlated_ratio_median"],
            "R12C_NEC005_mean_energy_max_over_min": syn["diagnostic_validation"]["NEC_005_mean_energy_max_over_min"],
            "R12C_H_null": syn["null_mitigation"]["H_null_abs_mean_pair_interaction"],
            "R12C_null_mitigation_pass_all_three_comparators": syn["null_mitigation"]["null_mitigation_pass_all_three_comparators"],
            "R12C_known_signal_preservation_pass": syn["known_signal_preservation"]["known_signal_preservation_pass"],
            "R12C_known_signal_retention": syn["known_signal_preservation"]["criterion_retention_ge_0.75_at_SNR_0.5_and_2.0"]["retention"],
            "R12C_coverage_fraction_mean": cov["summary_coverage_mean"],
            "R12C_coverage_fraction_range": [cov["summary_coverage_min"], cov["summary_coverage_max"]],
            "R12E_analytic_validation_A_spearman_K_exact": ret["analytic_validation_vs_R11_synthetic_null"]["A_r11"]["spearman_K_exact_vs_observed"],
            "R12E_analytic_validation_C_spearman_K_exact": ret["analytic_validation_vs_R11_synthetic_null"]["C_rho0.01_r11"]["spearman_K_exact_vs_observed"],
            "R12E_analytic_validation_A_spearman_K_train": ret["analytic_validation_vs_R11_synthetic_null"]["A_r11"]["spearman_K_train_vs_observed"],
            "R12E_analytic_validation_C_spearman_K_train": ret["analytic_validation_vs_R11_synthetic_null"]["C_rho0.01_r11"]["spearman_K_train_vs_observed"],
            "R12E_gap_pearson_A": ret["n3_n9_gap_validation"]["A_r11"]["pearson_K_exact_gap_vs_observed_gap"],
            "R12E_gap_pearson_C": ret["n3_n9_gap_validation"]["C_rho0.01_r11"]["pearson_K_exact_gap_vs_observed_gap"],
            "R12E_primary_I_F1_C1": {a: ret["primary_interaction_results"][a]["I_F1_minus_C1_nmse"] for a in ret["arms"]},
        },
        "publication_novelty_assessment": {
            "verdict": "bounded methodological warning/diagnostic contribution; not a new general learning theorem",
            "established_ingredients": [
                "Ridge risk / random-design risk depends on covariance spectrum (Hsu et al.; Mourtada; Tsigler & Bartlett)",
                "Effective degrees of freedom is not a complete complexity measure under adaptivity/selection (Janson et al.; Kaufman & Rosset; Ye; Luan et al.)",
                "Participant diversity and segment count are not interchangeable (Bomatter & Gouk; Ooi et al.)",
                "Subject-wise leakage-aware evaluation and nuisance controls are necessary (NeuroSync-Bench; Hewitt & Liang)",
            ],
            "defensible_new_contributions": [
                "Exact finite-sample conditional null prediction-energy formula for the frozen standardized intercept-inclusive Ridge readout under independent and temporally correlated targets",
                "Exact matched-effective-df and eval-alignment counterexamples showing matched df does not guarantee matched prediction energy",
                "Explicit G/I/Arm-A-minus-C prediction-energy decomposition and adaptive-CV selection mechanism for allocation/representation comparisons",
                "Predeclared 600-repetition synthetic mechanism validation across spectra/dimensions/shifts/temporal correlation and known-signal SNR controls",
                "Train-only inner-fold null-energy diagnostic and calibrated complexity control evaluated against tuned Ridge, fixed normalized penalty and matched effective df with declared success/failure criteria",
                "Retrospective validation on frozen ds007216 caches and R11 synthetic-null evidence (bounded, no new data)",
            ],
        },
        "strongest_defensible_claims": [
            strongest,
            "Under the frozen standardized Ridge readout, representation-dependent allocation interactions G/I and Arm A-minus-C contrasts include a prediction-energy component that is nonzero even for null targets; analytic matched-df counterexamples prove that matched effective df does not guarantee matched prediction energy (30.7% random-X gap; 19.6x eval-alignment ratio in exact fixtures), and i.i.d.-null conditional energy agrees with synthetic MC within tolerance in 84/84 cells.",
            "The tested train-only inner-fold energy-budget control (NEC) did not satisfy the predeclared null-reduction criteria and over-regularized known-signal prediction (pooled high-SNR retention 0.13-0.22; negative improvement in the shift+temporal-correlation scenario); temporal correlation inflated realized null energy by median 4.47x relative to the i.i.d. proxy, yielding pooled diagnostic rank Spearman 0.740 (<0.80) and severe participant-t CI undercoverage (mean 12.3% nominal 95%).",
            "On frozen ds007216 caches the i.i.d.-proxy diagnostic failed the predeclared retrospective thresholds (Spearman K_exact-observed 0.292 adaptive / 0.171 fixed-df; N3-N9 gap Pearson 0.640/0.420); the new NEC_0.05 real F1-C1 interaction was -0.00411 versus Arm A +0.00449 (similar magnitude, sign reversal), while replay parity against R10/R11 was <=1.35e-10. No mitigation or prospective validation claim is supported.",
        ],
        "remaining_reviewer_risks": [
            "Finite-sample prediction-energy algebra is exact for the linear Gaussian/null setup; adaptive CV selection expectation is characterized theoretically/Monte-Carlo, not a closed-form finite-sample theorem.",
            "Synthetic scenarios are controlled idealizations; spectra/participant-shift/temporal models may not cover all real EEG representation geometries.",
            "ds007216 has n=13 evaluation participants, fragmented/quasi-rest ExperienceSampling recordings, inconclusive absolute predictive validity, and R11 known temporal-shift/test-retest limitations; NeuroBOLT evidence is public historical aggregate only.",
            "Known-signal preservation is evaluated on synthetic planted rank-4 signals; real distributed neural signal recovery under energy-budget control remains unverified.",
            "Retrospective control effect on ds007216 is descriptive without signal truth; a reduced/strengthened interaction cannot be labelled artifact or true signal from observational data alone.",
            "No prospective independent-cohort validation, no new dataset, no manuscript drafting; external publication requires prospective preregistered validation and reviewer scrutiny of matched-df/energy distinctions.",
        ],
        "required_prospective_validation": [
            "Preregister a target-blind complexity-control rule (including energy budget and any temporal-correlation inflation factor) on independent cohorts/representations before outcome access.",
            "Validate known-signal preservation across SNR/signal geometries including dense distributed and low-rank signals and realistic participant/session shifts.",
            "Test whether energy-calibrated readouts change representation/allocation rankings under prospective held-out evaluation with adequate participant N and prespecified uncertainty coverage.",
            "Compare against fixed normalized penalty, matched effective df and tuned Ridge with independent implementation verification and full resource/privacy accounting.",
            "Only after prospective validation consider a methodological warning paper; do not frame current results as a positive allocation/pretraining replication or clinical claim.",
        ],
        "figures": sorted(p.name for p in HERE.glob("R12_FIG_*.png")),
        "deliverables": sorted(p.name for p in HERE.iterdir() if p.is_file()),
        "explicit_stop": "STOP after ICME-R12; no manuscript drafting, no third-dataset execution, no R13/exploratory expansion.",
    }
    rc.write_json(HERE / "R12_SCIENTIFIC_DECISION.json", decision)
    print(json.dumps({"final_decision": decision["final_decision"],
                      "synthetic": syn_label, "retrospective": retro_label}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
