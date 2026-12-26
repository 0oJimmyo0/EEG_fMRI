#!/usr/bin/env python3
"""P7-A2-P statistical design audit and operating-characteristic simulations.

- Audits P7-R0 MDD/power/Holm calculations under consistent significance
  conventions (single contrast 95% CI upper<0 and Holm-W family m=3).
- Simulates the complete proposed confirmation rule: practical magnitude
  |I|>=0.01, directional consistency >=75% negative, 95% paired-t CI upper<0,
  and Holm-adjusted one-sided paired-t p<=0.05 across m prespecified contrasts.
- Quantifies conditional-on-shared-training-core vs population inference.
- Evaluates deterministic attrition scenarios (technical pilots withheld;
  candidate pool N=47) and support requirements for observation-count vs
  duration-matched sensitivity.

No participant data, raw signals or outcome access. Writes
P7A2P_STATISTICAL_OC_RESULTS.json.
"""
import json, math
from pathlib import Path
import numpy as np
from scipy import stats, optimize

HERE = Path(__file__).resolve().parent
RNG_SEED = 20261221


def exact_mdd_delta(n, alpha, power=0.80):
    df = n - 1
    crit = stats.t.ppf(1.0 - alpha, df)
    def f(delta):
        return 1.0 - stats.nct.cdf(crit, df, delta) - power
    return float(optimize.brentq(f, 0.0, 30.0))


def exact_power_delta(n, delta, alpha):
    df = n - 1
    crit = stats.t.ppf(1.0 - alpha, df)
    return float(1.0 - stats.nct.cdf(crit, df, delta))


def holm_adjust(pvals):
    """Holm-Bonferroni step-down adjusted p-values for shape (..., m)."""
    p = np.asarray(pvals, dtype=float)
    m = p.shape[-1]
    order = np.argsort(p, axis=-1)
    sorted_p = np.take_along_axis(p, order, axis=-1)
    mult = np.arange(m, 0, -1, dtype=float)
    adj_sorted = np.maximum.accumulate(np.minimum(1.0, sorted_p * mult), axis=-1)
    adj = np.empty_like(adj_sorted)
    np.put_along_axis(adj, order, adj_sorted, axis=-1)
    return adj


def simulate_rule(n_eval, sigma, effect, m=3, rho=0.0, reps=5000, seed=0,
                  magnitude_threshold=0.01, directional_fraction=0.75, alpha=0.05):
    rng = np.random.RandomState(seed)
    # effects vector: all m contrasts share the same effect for family-power table
    means = np.full(m, -abs(float(effect)))
    z_common = rng.randn(reps, n_eval, 1)
    z_ind = rng.randn(reps, n_eval, m)
    if rho > 0:
        x = sigma * (math.sqrt(rho) * z_common + math.sqrt(1.0 - rho) * z_ind)
    else:
        x = sigma * z_ind
    x = x + means[None, None, :]
    mean = x.mean(axis=1)  # reps x m
    sd = x.std(axis=1, ddof=1)
    se = sd / math.sqrt(n_eval)
    df = n_eval - 1
    tcrit = stats.t.ppf(1.0 - alpha / 2.0, df)  # two-sided 95% CI
    tstat = np.where(se > 0, mean / se, 0.0)
    # one-sided negative p-value
    p_one = np.where(mean < 0, stats.t.sf(-tstat, df), stats.t.sf(tstat, df))
    # actually for mean<0, tstat<0; one-sided p = P(T <= tstat) = t.cdf(tstat,df)
    p_one = stats.t.cdf(tstat, df)
    p_holm = holm_adjust(p_one)
    ci_upper = mean + tcrit * se
    ci_lower = mean - tcrit * se
    neg_fraction = (x < 0).mean(axis=1)  # reps x m
    crit_dir = neg_fraction >= math.ceil(directional_fraction * n_eval) / n_eval - 1e-12
    crit_mag = np.abs(mean) >= magnitude_threshold
    crit_sign = mean < 0
    crit_ci = ci_upper < 0.0
    crit_holm = p_holm <= alpha
    confirmed = crit_mag & crit_sign & crit_dir & crit_ci & crit_holm
    any_conf = confirmed.any(axis=1)
    # also single-contrast rule (no multiplicity Holm) for comparison
    single_conf = crit_mag & crit_sign & crit_dir & crit_ci & (p_one <= 0.05)
    return {
        "per_contrast_power": confirmed.mean(axis=0).tolist(),
        "mean_power_per_contrast": float(confirmed.mean()),
        "family_power_any": float(any_conf.mean()),
        "single_no_multiplicity_power": float(single_conf.mean()),
        "component_rates": {
            "sign": float(crit_sign.mean()),
            "magnitude_ge_0.01": float(crit_mag.mean()),
            "directional_ge75pct": float(crit_dir.mean()),
            "ci95_upper_lt0": float(crit_ci.mean()),
            "holm_le0.05": float(crit_holm.mean()),
            "all_conjunction": float(confirmed.mean()),
        },
        "ci_upper_quantiles": [float(np.quantile(ci_upper, q)) for q in (0.025, 0.5, 0.975)],
    }


def main():
    out = {"schema": "p7a2p-statistical-oc-results-v1", "stage": "P7-A2-P",
           "rng_seed": RNG_SEED, "no_participant_data": True}

    # ---------------- audit of P7-R0 power/multiplicity ----------------
    audit = {"p7r0_single_contrast_exact_nct": {}, "p7r0_normal_approx": {},
             "holm_exact_first_step": {}}
    for n in [10, 12, 15, 20, 25, 30]:
        d_ex = exact_mdd_delta(n, 0.025)
        d_norm = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
        audit["p7r0_single_contrast_exact_nct"][str(n)] = {
            "delta": d_ex,
            "mdd_sd025": d_ex * 0.025 / math.sqrt(n),
            "mdd_sd030": d_ex * 0.030 / math.sqrt(n),
            "mdd_sd0375": d_ex * 0.0375 / math.sqrt(n),
            "mdd_sd050": d_ex * 0.050 / math.sqrt(n),
        }
        audit["p7r0_normal_approx"][str(n)] = {
            "delta": d_norm,
            "mdd_sd0375": d_norm * 0.0375 / math.sqrt(n),
        }
        row = {}
        for m in [3, 5, 6, 10]:
            alpha = 0.05 / m
            crit_t = stats.t.ppf(1.0 - alpha, n - 1)
            def f(delta):
                return 1.0 - stats.nct.cdf(crit_t, n - 1, delta) - 0.80
            delta_m = float(optimize.brentq(f, 0.0, 30.0))
            # Normal approx with same one-sided alpha for comparison
            z_m = stats.norm.ppf(1.0 - alpha) + stats.norm.ppf(0.80)
            row[str(m)] = {
                "alpha_first_step": alpha,
                "delta_exact_t": delta_m,
                "mdd_sd0375_exact_t": delta_m * 0.0375 / math.sqrt(n),
                "delta_normal": float(z_m),
                "normal_multiplier_vs_single": float(z_m / (stats.norm.ppf(0.975) + stats.norm.ppf(0.80))),
                "exact_multiplier_vs_exact_single": float(delta_m / d_ex),
            }
        audit["holm_exact_first_step"][str(n)] = row
    out["audit_p7r0"] = audit

    # ---------------- complete-rule Monte Carlo ----------------
    n_list = [10, 12, 15, 20, 30]
    sigma_list = [0.025, 0.030, 0.0375, 0.050]
    effect_list = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]
    sim = {"m_primary": 3, "alpha": 0.05, "magnitude_threshold": 0.01,
           "directional_fraction": 0.75, "reps_per_cell": 5000,
           "cells": {}}
    seed_counter = 1000
    for n in n_list:
        for sigma in sigma_list:
            for eff in effect_list:
                key = f"n{n}|sd{sigma:.4f}|eff{eff:.2f}|m3|rho0"
                seed_counter += 1
                sim["cells"][key] = simulate_rule(n, sigma, eff, m=3, rho=0.0,
                                                   reps=5000, seed=seed_counter)
    # correlated-family sensitivity for selected cells
    corr_cells = {}
    for n in [12, 20]:
        for sigma in [0.030, 0.0375]:
            for eff in [0.02, 0.03, 0.04]:
                for rho in [0.3, 0.5]:
                    key = f"n{n}|sd{sigma:.4f}|eff{eff:.2f}|m3|rho{rho:.1f}"
                    seed_counter += 1
                    corr_cells[key] = simulate_rule(n, sigma, eff, m=3, rho=rho, reps=5000, seed=seed_counter)
    sim["correlated_family_sensitivity"] = corr_cells
    # family m=5 sensitivity (M1/M2 added) for selected cells
    m5_cells = {}
    for n in [12, 20]:
        for sigma in [0.030, 0.0375]:
            for eff in [0.02, 0.03]:
                key = f"n{n}|sd{sigma:.4f}|eff{eff:.2f}|m5|rho0"
                seed_counter += 1
                m5_cells[key] = simulate_rule(n, sigma, eff, m=5, rho=0.0, reps=4000, seed=seed_counter)
    sim["family_m5_sensitivity"] = m5_cells
    out["confirmation_rule_simulation"] = sim

    # ---------------- hierarchical training-core uncertainty ----------------
    hier = {"sigma_eval": 0.0375, "reps": 20000, "cells": {}}
    rng = np.random.RandomState(RNG_SEED + 7)
    for n_eval in [10, 12, 20, 30]:
        for sigma_core in [0.0, 0.01, 0.02, 0.03]:
            reps = hier["reps"]
            b_core = rng.normal(0.0, sigma_core, size=reps)
            xbar = b_core + rng.normal(0.0, hier["sigma_eval"] / math.sqrt(n_eval), size=reps)
            s = hier["sigma_eval"] * np.sqrt(rng.chisquare(n_eval - 1, size=reps) / (n_eval - 1))
            se = s / math.sqrt(n_eval)
            tcrit = stats.t.ppf(0.975, n_eval - 1)
            lo = xbar - tcrit * se
            hi = xbar + tcrit * se
            # coverage of population mean 0 (core effect is random nuisance) and of conditional cohort mean b_core
            cov_pop = float(np.mean((lo <= 0) & (hi >= 0)))
            cov_cond = float(np.mean((lo <= b_core) & (hi >= b_core)))
            hier["cells"][f"n{n_eval}|core_sd{sigma_core:.2f}"] = {
                "conditional_ci95_halfwidth_mean": float(np.mean(tcrit * se)),
                "coverage_population_mean": cov_pop,
                "coverage_conditional_on_core_mean": cov_cond,
                "core_sd_share_of_total_sd": float(sigma_core / math.sqrt(sigma_core ** 2 + (hier["sigma_eval"] / math.sqrt(n_eval)) ** 2)) if sigma_core > 0 else 0.0,
            }
    out["hierarchical_training_core_uncertainty"] = hier

    # ---------------- attrition scenarios ----------------
    att = {"candidate_pool_after_technical_pilots": 47,
           "technical_pilots_withheld": 3,
           "min_eligible_total": 20, "training_core": 10,
           "p_elig_values": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
           "cells": {}}
    N = att["candidate_pool_after_technical_pilots"]
    for p in att["p_elig_values"]:
        dist = stats.binom.pmf(np.arange(N + 1), N, p)
        eligible = np.arange(N + 1)
        n_eval_vals = np.maximum(0, eligible - 10)
        prob_ge20 = float(1.0 - stats.binom.cdf(19, N, p))
        # conditional expected n_eval given eligible>=20
        mask = eligible >= 20
        exp_eval = float(np.sum(dist[mask] * n_eval_vals[mask]) / max(1e-15, prob_ge20))
        att["cells"][f"p{p:.2f}"] = {
            "prob_eligible_ge20": prob_ge20,
            "expected_eligible": float(N * p),
            "conditional_expected_eval": exp_eval,
            "prob_eval_ge10": prob_ge20,
            "prob_eval_ge20": float(1.0 - stats.binom.cdf(29, N, p)),
        }
    # pilot evidence: 3/3 pass lower one-sided 95% Clopper-Pearson bound; do not treat as cohort p_elig
    att["pilot_3of3_clopper_pearson_lower_95_one_sided"] = float(stats.beta.ppf(0.05, 3, 1))
    att["pilot_3of3_clopper_pearson_lower_95_two_sided"] = float(stats.beta.ppf(0.025, 3, 1))
    att["pilot_note"] = "3 technical pilots test pipeline qualification only; even 3/3 pass gives wide binomial uncertainty and is not sufficient evidence of cohort eligibility. Full pre-outcome cohort QC is required."
    out["attrition"] = att

    # ---------------- support: observation-count vs duration-matched ----------------
    tr_hist = 2.1
    tr_new = 1.94
    hist = {"B1440": {3: 480, 6: 240, 9: 160}, "B720": {3: 240, 6: 120, 9: 80}, "B360": {3: 120, 6: 60, 9: 40}}
    support = {
        "observation_count_primary": {
            "budget": 1440, "frames": {"N3": 480, "N6": 240, "N9": 160},
            "support_S": 501, "tr_s": tr_new,
            "durations_s": {"N3": 480 * tr_new, "N6": 240 * tr_new, "N9": 160 * tr_new},
            "historical_durations_s": {"N3": 480 * tr_hist, "N6": 240 * tr_hist, "N9": 160 * tr_hist},
            "min_saved_volumes_for_S501": int(8 + math.ceil(16.0 / tr_new - 1e-12) + 501),
            "max_possible_V661": int(661 - 8 - math.ceil(16.0 / tr_new - 1e-12)),
            "fits_expected_charite_661": bool(661 - 8 - math.ceil(16.0 / tr_new - 1e-12) >= 501),
        },
        "duration_matched_sensitivity": {
            "historical_TR_s": tr_hist, "native_TR_s": tr_new,
            "historical_durations_s": {"N3": 1008.0, "N6": 504.0, "N9": 336.0},
            "raw_duration_frame_ratios": {k: v / tr_new for k, v in {"N3": 1008.0, "N6": 504.0, "N9": 336.0}.items()},
            "integer_exact_equal_budget_solution": {
                "budget": 1566, "frames": {"N3": 522, "N6": 261, "N9": 174},
                "durations_s": {"N3": 522 * tr_new, "N6": 261 * tr_new, "N9": 174 * tr_new},
                "duration_deviation_pct": {"N3": (522 * tr_new / 1008.0 - 1) * 100,
                                           "N6": (261 * tr_new / 504.0 - 1) * 100,
                                           "N9": (174 * tr_new / 336.0 - 1) * 100},
                "note": "exact equal integer budget nearest to historical duration ratio; changes total frames and per-arm frame counts; sensitivity only, never primary",
            },
            "proposed_duration_matched_support_S": 560,
            "min_saved_volumes_for_560": int(8 + math.ceil(16.0 / tr_new - 1e-12) + 560),
            "fits_expected_charite_661": bool(661 - 8 - math.ceil(16.0 / tr_new - 1e-12) >= 560),
        },
    }
    out["support_observation_vs_duration"] = support

    # ---------------- write ----------------
    p = HERE / "P7A2P_STATISTICAL_OC_RESULTS.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    # concise summary print
    print(json.dumps({
        "audit_n12_exact_mdd_sd0375": round(audit["p7r0_single_contrast_exact_nct"]["12"]["mdd_sd0375"], 4),
        "holtex_n12_m3_first_step_delta": round(audit["holm_exact_first_step"]["12"]["3"]["delta_exact_t"], 3),
        "sim_key": {
            k: {kk: round(v[kk], 3) if isinstance(v[kk], float) else v[kk]
                for kk in ("family_power_any", "single_no_multiplicity_power", "component_rates")}
            for k, v in sim["cells"].items()
            if k in ("n12|sd0.0375|eff0.00|m3|rho0", "n12|sd0.0375|eff0.02|m3|rho0",
                     "n12|sd0.0375|eff0.03|m3|rho0", "n20|sd0.0375|eff0.03|m3|rho0",
                     "n12|sd0.0375|eff0.01|m3|rho0")
        },
        "attrition_N47_p05": round(att["cells"]["p0.50"]["prob_eligible_ge20"], 4),
        "out": p.name,
    }, indent=2))


if __name__ == "__main__":
    main()
