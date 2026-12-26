#!/usr/bin/env python3
"""Generate public-safe FINAL_R12F_REPORT.md from verified R12F summary artifacts."""
from __future__ import annotations

import csv
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12f_common as rc  # noqa: E402


def _load(name):
    p = HERE / name
    if not p.is_file():
        return None
    return rc.load(p)


def _csv(name):
    p = HERE / name
    if not p.is_file():
        return []
    return list(csv.DictReader(open(p, newline="", encoding="utf-8")))


def fmt(x, nd=6):
    if x is None:
        return "n/a"
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def pct(x, nd=1):
    try:
        return f"{100.0 * float(x):.{nd}f}%"
    except Exception:
        return "n/a"


def main() -> int:
    dec = _load("R12F_SCIENTIFIC_DECISION.json") or {}
    sh = _load("R12F_A_SHARED_SUMMARY.json") or {}
    der = _load("R12F_B_DERIVATION_VERIFICATION.json") or {}
    pre = _load("R12F_PREEXECUTION_TESTS.json") or {}
    nul = _load("R12F_C_NULL_ANALYSIS.json") or {}
    sur = _load("R12F_C_SURROGATE_ANALYSIS.json") or {}
    kno = _load("R12F_C_KNOWN_ANALYSIS.json") or {}
    ret = _load("R12F_D_RETRO_SUMMARY.json") or {}
    led = _load("R12F_RESOURCE_LEDGER.json") or {}
    ver = _load("R12F_INDEPENDENT_VERIFICATION_RECEIPT.json")
    lines = []
    A = lines.append
    A("# ICME-R12F Final Report — Paired Allocation-Interaction Uncertainty and Covariance-Aware Null Diagnostics")
    A("")
    A("**Stage:** ICME-R12F-A through R12F-D. **Starting verified HEAD:** "
      f"`{dec.get('starting_head', rc.STARTING_HEAD)}` on `codex/t0-transfer` (PR #3).")
    A("**Execution status:** complete; **STOP after ICME-R12F**. No manuscript drafting, no new mitigation search, "
      "no R13, no new participant data/checkpoints/downloads, no new NeuroBOLT access, no third-dataset, no R11G/ACM MM access.")
    A("**Preservation:** all R12 and earlier frozen artifacts, findings, negative decisions and exposure restrictions are preserved unchanged. "
      "All R12F numerical code/aggregates are public-safe; private arrays/receipts remain outside Git.")
    A("")
    A("## 1. R12F-A — Statistical review, coverage estimand and shared-manifest sensitivity")
    A("")
    A("Primary literature matrix (`R12F_A_LITERATURE_MATRIX.csv/.json`, 14 rows) covers Bates et al. (JASA 2024), "
      "Nadeau & Bengio (2003), Atanasov et al. (ICML 2025), Efron (1983), hierarchical/cluster bootstrap sources, "
      "Imhof (1961), and surrogate-data primary sources (Theiler et al. 1992; Prichard & Theiler 1994; Ebisuzaki 1997; Lancaster et al. 2018). "
      "The R12 12.3% coverage fixture was audited as a fixed-design training-target energy estimand (estimand 2) whose participant-t interval is invalid; "
      "it was not a test of fixed-model evaluation-participant, training-cohort-resampling, or joint-population estimands.")
    A("")
    A("**Allocation seed audit.** R12's original synthetic script used scenario-specific allocation seeds "
      "`r12-synth-alloc|<scenario>|<rep>|<alloc>`, giving different N3 subsets, N9 offsets and inner folds to each scenario, "
      "whereas the R10/R11 real-data contract uses one shared manifest across representations/arms. "
      "R12F-A reran the eight R12 null scenarios ×600 repetitions ×eight arms with identical feature/target seeds but one shared manifest per repetition "
      "(`max_closure = " + fmt(sh.get("max_closure")) + "`).")
    A("")
    A("**Frozen shared-manifest label:** `" + str(sh.get("shared_manifest_label")) + "` "
      f"(all paired differences within 3 SE = {sh.get('all_diffs_within_3se')}; "
      f"all mean signs agree = {sh.get('all_mean_signs_agree')}; "
      f"mean per-repetition sign agreement = {fmt(sh.get('mean_per_rep_sign_agreement'), 3)}).")
    A("")
    A("| Arm | H_null original | H_null shared |")
    A("|---|---:|---:|")
    for arm in sh.get("arms", []):
        A(f"| {arm} | {fmt(sh['H_null_original'][arm])} | {fmt(sh['H_null_shared'][arm])} |")
    A("")
    A("High rejection of `I=0` under a correctly specified nonzero null is not a false positive. "
      "For `fixed_df_0.05` on the AR shift pair under shared manifest, zero-rejection is 0.622 while centered/correct-null rejection is 0.090 "
      "(mean interaction +5.41e-3); see `R12F_A_SHARED_INTERACTIONS.csv` and `R12F_A_SHARED_MANIFEST_RESULTS.md`. "
      "Fixed-arm correct-null rejection generally clustered near nominal under the shared manifest, whereas tuned Arm A remained over-rejecting "
      "(centered rejection up to 0.327) due to outcome-dependent CV selection and training-target uncertainty.")
    A("")
    A("## 2. R12F-B — Paired analytical characterization")
    A("")
    A(f"Paired analytical derivations and independent verification: **{der.get('status')}** "
      f"({der.get('n_checks')} checks, {der.get('n_failures')} failures). "
      "Finite-sample mean/variance/cross-covariance formulas for fixed-arm paired energy, alignment and total NMSE interactions "
      "were derived from the R12B quadratic/bilinear operators in shared union target coordinates, covering intercept/centering, "
      "shared training rows, overlapping temporal/participant blocks, multi-ROI weighting, common-reference normalization, and "
      "energy-alignment covariance. Fixed-V exactness does not transfer to estimated/random-denominator normalization; "
      "adaptive-CV selection has no fixed-operator closed form and requires full-pipeline surrogate refits.")
    A("")
    A("Pre-execution deterministic tests: **" + str(pre.get("status")) + "** "
      f"({pre.get('n_checks')} checks, {pre.get('n_failures')} failures).")
    A("")
    A("## 3. R12F-C — Covariance-aware null diagnostic validation")
    A("")
    A("Primary null grid: 5 scenarios ×600 shared-manifest repetitions ×4 readouts, fixed V_r=1, primary pairs "
      "pl_p800_iid−iso_p800_iid, shift_p800_iid−pl_p800_iid and ar_shift_pl_p800−ar_iso_p800. "
      "Fixed-arm oracle covariance is the known-Gaussian-covariance benchmark; AR(1) and tapered empirical covariance are estimated train-only; "
      "i.i.d. proxy is the existing R12 proxy.")
    A("")
    A("| Method | Component | Mean abs norm. bias | MAE(mean) | Spearman | Median var ratio | 95% coverage |")
    A("|---|---|---:|---:|---:|---:|---:|")
    for key in ("oracle_metrics", "iid_metrics", "ar1_metrics", "emp_metrics"):
        mm = nul.get(key, {})
        for comp in ("energy", "total"):
            d = mm.get(comp, {})
            A(f"| {key.replace('_metrics', '')} | {comp} | {fmt(d.get('mean_abs_normalized_bias'), 4)} | "
              f"{fmt(d.get('mean_mae_mu_tau'), 8)} | {fmt(d.get('mean_spearman_mu_tau'), 4)} | "
              f"{fmt(d.get('median_variance_ratio'), 4)} | {fmt(d.get('mean_interval_coverage'), 4)} |")
    A("")
    A("**Frozen classifications:** `" + str(dec.get("classifications", {}).get("oracle_covariance_validity")) + "`; "
      "`" + str(dec.get("classifications", {}).get("train_only_diagnostic_validity")) + "`.")
    A("")
    A("Strict train-only CV variant (no evaluation features/targets; observed inner-CV energy interaction):")
    A("")
    A("| Variant | MAE vs oracle CV mean | Spearman | 95% CV coverage |")
    A("|---|---:|---:|---:|")
    for meth in ("iid_cv", "ar1_cv", "emp_cv"):
        d = nul.get("strict_metrics", {}).get(meth, {})
        A(f"| {meth} | {fmt(d.get('mean_mae_mu_vs_oracle'), 8)} | {fmt(d.get('mean_spearman'), 4)} | {fmt(d.get('mean_interval_coverage'), 4)} |")
    A("")
    A("Participant-only t intervals for matched fixed-arm conditional mean `tau_cond`: energy coverage "
      f"{fmt(nul.get('participant_t_coverage_energy'), 4)}, total coverage {fmt(nul.get('participant_t_coverage_total'), 4)}, "
      f"energy centered rejection {fmt(nul.get('participant_t_centered_rejection_energy'), 4)}, total centered rejection "
      f"{fmt(nul.get('participant_t_centered_rejection_total'), 4)}. Participant-t classification: "
      f"`{dec.get('classifications', {}).get('train_only_diagnostic_validity', '').split(';')[-1]}`.")
    A("")
    A("Sign prediction on nontrivial cells: " + "; ".join(
        f"{m} mean={fmt(v.get('mean_sign_accuracy_nontrivial'), 4)}, all-rep={fmt(v.get('all_rep_sign_accuracy'), 4)}"
        for m, v in nul.get("sign_summary", {}).items()) + ". "
      "Reversal pattern match: " + "; ".join(
        f"{m}={fmt(v.get('pattern_match_accuracy'), 3)} (true reversals {v.get('n_true_reversals')})"
        for m, v in nul.get("reversal_summary", {}).items()) + ". "
      "No fixed-arm mean sign reversals occurred under the primary null, so the reversal criterion is trivially matched and is reported with that limitation. "
      "Reversal classification: `" + str(dec.get("classifications", {}).get("reversal_sign_accuracy")) + "`.")
    A("")
    if sur:
        A("### Full-pipeline surrogate null calibration (method 5)")
        A("")
        A(f"Nested design: {sur.get('designs')} designs × S={sur.get('s_draws')} train-only tapered-covariance surrogate draws × "
          f"H={sur.get('h_draws')} independent true-DGP test draws (600 total test draws/arm/component). "
          "All readouts, including Arm A inner-CV penalty selection, were refit inside each surrogate null draw.")
        A("")
        A("| Component | Rejection at 0.05 | 95% coverage | Surrogate-mean bias / sd(obs) | Var ratio (surr/obs) | Pass |")
        A("|---|---:|---:|---:|---:|---|")
        for comp, d in sur.get("by_component", {}).items():
            A(f"| {comp} | {fmt(d.get('rejection_rate_005'), 4)} | {fmt(d.get('coverage_95'), 4)} | "
              f"{fmt(d.get('bias_scaled'), 4)} | {fmt(d.get('var_ratio'), 4)} | {d.get('pass')} |")
        A("")
        alt_bits = []
        for comp, d in sur.get("by_component", {}).items():
            alt = d.get("alt_variance_ratios_sensitivity")
            if alt:
                alt_bits.append(
                    f"{comp}: conditional/unconditional={fmt(alt.get('conditional_var_over_unconditional_obs_var'), 4)}, "
                    f"pooled-mixture={fmt(alt.get('pooled_mixture_surrogate_var_over_test_var'), 4)}, "
                    f"conditional/residual={fmt(alt.get('mean_conditional_var_over_residual_test_var'), 4)}")
        if alt_bits:
            A("Variance-ratio sensitivity (the frozen verdict uses the pre-outcome ratio mean conditional surrogate variance / "
              "unconditional observed test variance): " + "; ".join(alt_bits) + ". "
              "The low energy/total conditional-variance ratios reflect strong between-design heterogeneity in conditional interactions; "
              "pooled-mixture ratios are closer to unity, while the energy pooled ratio remains marginally below 0.80 and the conditional/residual "
              "energy ratio indicates residual under-dispersion. Rejection, coverage and surrogate-mean bias pass for all three components.")
            A("")
        A(f"**Surrogate null classification:** `{sur.get('label')}`.")
        A("")
    if kno:
        A("### Known-signal controls")
        A("")
        A("SNR=8.0 conditional signal-induced total-interaction shifts (fixed arms; analytical alternative minus null conditional mean):")
        A("")
        A("| Group | Arm | True signal shift | Shift / null predictive SD | Oracle null-interval rejection (observed) |")
        A("|---|---|---:|---:|---:|")
        for c in kno.get("genuine_signal_cells", []):
            A(f"| {c.get('group')} | {c.get('arm')} | {fmt(c.get('true_signal_shift'), 6)} | "
              f"{fmt(c.get('shift_over_null_sd'), 2)} | {fmt(c.get('oracle_null_interval_rejection_rate_obs'), 3)} |")
        A("")
        A("Known-signal surrogate null (method 5) total-interaction power/rejection rates by SNR (max across arms):")
        A("")
        if "surrogate_known" in kno:
            A("| Group | SNR | Max total rejection | Max energy rejection |")
            A("|---|---:|---:|---:|")
            for g, dd in kno["surrogate_known"].items():
                for s, cc in dd.items():
                    vals = []
                    for comp in ("total", "energy"):
                        z = cc.get(comp)
                        vals.append(float(z[0]) if z else float("nan"))
                    A(f"| {g} | {s} | {fmt(vals[0], 4)} | {fmt(vals[1], 4)} |")
            A("")
        A(f"**Known-signal classification:** `{dec.get('classifications', {}).get('known_signal_discrimination')}`.")
        A("")
    if ret:
        A("## 4. R12F-D — Retrospective ds007216 phase-randomized surrogate null (exploratory)")
        A("")
        A("Frozen ds007216 B360 caches only; no new data/download/access. Full-pipeline phase-randomized surrogate targets were refit "
          "for Arm A (including inner-CV penalty selection), fixed_df_0.01 and fixed_norm_100, with observed common-reference V_r frozen "
          "across surrogate refits; S=199 draws; reps F1/C1 primary and C2/F2 sensitivity; phase variants `mean_preserved` primary and `centered` sensitivity.")
        A("")
        A(f"Observed primary interaction replay parity vs frozen R12 private arrays: max abs diff = "
          f"{fmt(ret.get('parity_max_abs_phase_G_vs_R12_private'), 3)} (n=13 participants).")
        A("")
        A("Primary observed F1−C1 interaction (total NMSE):")
        A("")
        A("| Arm | Observed mean | 95% t CI low | 95% t CI high |")
        A("|---|---:|---:|---:|")
        for r in ret.get("primary_F1_minus_C1_observed", []):
            if r.get("component") == "total":
                A(f"| {r.get('arm')} | {fmt(r.get('observed_mean'), 6)} | {fmt(r.get('ci95_t_low'), 6)} | {fmt(r.get('ci95_t_high'), 6)} |")
        A("")
        A("Observed vs phase-surrogate null for primary F1−C1 (observed mean, surrogate mean, 95% surrogate interval, two-sided add-one p):")
        A("")
        A("| Variant | Component | Arm | Observed | Surr mean | q025 | q975 | p | Exceeds |")
        A("|---|---|---|---:|---:|---:|---:|---:|---|")
        for r in ret.get("surrogate_rows", []):
            if r.get("contrast") == "F1_minus_C1" and r.get("variant") == "mean_preserved":
                A(f"| mean_preserved | {r.get('component')} | {r.get('arm')} | {fmt(r.get('observed_mean'), 6)} | "
                  f"{fmt(r.get('surr_mean'), 6)} | {fmt(r.get('surr_q025'), 6)} | {fmt(r.get('surr_q975'), 6)} | "
                  f"{fmt(r.get('rank_p_two_sided_add1'), 4)} | {r.get('exceeds_null')} |")
        A("")
        A("| Variant | Component | Arm | Observed | Surr mean | q025 | q975 | p | Exceeds |")
        A("|---|---|---|---:|---:|---:|---:|---:|---|")
        for r in ret.get("surrogate_rows", []):
            if r.get("contrast") == "F1_minus_C1" and r.get("variant") == "centered":
                A(f"| centered | {r.get('component')} | {r.get('arm')} | {fmt(r.get('observed_mean'), 6)} | "
                  f"{fmt(r.get('surr_mean'), 6)} | {fmt(r.get('surr_q025'), 6)} | {fmt(r.get('surr_q975'), 6)} | "
                  f"{fmt(r.get('rank_p_two_sided_add1'), 4)} | {r.get('exceeds_null')} |")
        A("")
        A("Classification counts for primary F1−C1:")
        counts = {}
        for c in ret.get("classification_rows", []):
            if c.get("contrast") == "F1_minus_C1":
                counts[c.get("classification")] = counts.get(c.get("classification"), 0) + 1
        A(", ".join(f"`{k}`={v}" for k, v in counts.items()))
        A("")
        A("**Retrospective classification:** `" + str(dec.get("classifications", {}).get("retrospective_diagnostic_evidence")) + "`. "
          "Phase randomization preserves per-participant temporal spectra and circular cross-ROI covariance (with participant means kept or removed by variant), "
          "not exact linear-edge autocovariance; ds007216 is fragmented/quasi-rest, n=13, and these analyses are exploratory. "
          "Exceedance or non-exceedance does not establish causal mediation or neural alignment.")
        A("")
    A("## 5. Final scientific decision")
    A("")
    A(f"**Final decision:** `{dec.get('final_decision')}`")
    A("")
    A("| Domain | Classification |")
    A("|---|---|")
    for k, v in dec.get("classifications", {}).items():
        A(f"| {k} | `{v}` |")
    A("")
    A("### Strongest defensible claims")
    for c in dec.get("strongest_defensible_claims", []):
        A(f"- {c}")
    A("")
    A("### Remaining reviewer risks and limitations")
    for c in dec.get("remaining_reviewer_risks", []):
        A(f"- {c}")
    A("")
    A("### Required next steps if further work is authorized")
    for c in dec.get("required_next_steps_if_further_work_authorized", []):
        A(f"- {c}")
    A("")
    A("## 6. Resources, independent verification and STOP")
    A("")
    A(f"- Conservative CPU: **{fmt(led.get('cpu_core_hours_conservative'), 3)} core-hours** (cap ≤{led.get('cpu_core_hours_max_allowed')}); "
      f"workers max **{led.get('max_concurrent_cpu_workers')}**; GPU **{led.get('gpu_a6000_hours')} h** (cap 0).")
    A(f"- Incremental private storage: **{fmt(led.get('private_storage_gb'), 3)} GB** (cap ≤15 GB); "
      f"new participant payload/downloads/checkpoints/NeuroBOLT/third-dataset/R11G/ACM MM access: 0.")
    A(f"- Resource caps pass: **{led.get('all_caps_pass')}**.")
    if ver:
        A(f"- Independent verification: **{ver.get('status')}** ({ver.get('n_checks')} checks, {ver.get('n_failures')} failures); "
          "receipt `R12F_INDEPENDENT_VERIFICATION_RECEIPT.json` verifies frozen hashes, derivation fixtures, regeneration/replay, summary/p-value/classification recomputation, "
          "closure, privacy/public safety and resource caps without importing production summaries for core checks.")
    else:
        A("- Independent verification: receipt `R12F_INDEPENDENT_VERIFICATION_RECEIPT.json` is generated after this report by the independent verifier.")
    A("- **STOP after ICME-R12F.** No manuscript drafting, no new mitigation search, no R13, no further experiments or data access.")
    A("")
    (HERE / "FINAL_R12F_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote FINAL_R12F_REPORT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
