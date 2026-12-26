#!/usr/bin/env python3
"""ICME-R16D Task 3: Build machine-readable claim-to-evidence ledger,
additive claim erratum, and booktabs LaTeX tables (no internal stage codes
in reader-facing table captions/labels).
"""
from __future__ import annotations

import csv
import json
import pathlib
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R16CR_DIR = WT / "pilot/transfer/icme_r16cr"
R16CS_DIR = WT / "pilot/transfer/icme_r16cs"
R16C_DIR = WT / "pilot/transfer/icme_r16c"

EXT_REF = "47f8bbe467dbe1e321363976159354eef9cc1f6d"


def main() -> int:
    ver = json.loads((HERE / "R16D_INDEPENDENT_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    r16cr = json.loads((R16CR_DIR / "R16CR_SUMMARY.json").read_text(encoding="utf-8"))
    r16cs = json.loads((R16CS_DIR / "R16CS_SUMMARY.json").read_text(encoding="utf-8"))
    r16c = json.loads((R16C_DIR / "R16C_TEMPORAL_SUMMARY.json").read_text(encoding="utf-8"))

    j_pool = ver["pooled_delta_D_3seed_participant_avg"]["joint_historical"]
    a_pool = ver["pooled_delta_D_3seed_participant_avg"]["alloc_only_historical"]
    j_sum = r16cr["primary_summary"]["joint_historical"]
    a_sum = r16cr["primary_summary"]["alloc_only_historical"]
    cv_sum = r16cs["primary_comparison_by_mode"]["cv_only"]

    claims = [
        {
            "claim_id": "C01_primary_ds003768_B270",
            "estimand": "D = [G_A(F1)-G_C(F1)] - [G_A(C1)-G_C(C1)]",
            "value": "prospective primary D > 0 (external immutable)",
            "population": "ds003768 resting run-2, 10 train / 12 untouched eval",
            "denominator": "n=12 eval participants, B270 (N3/N6/N9)",
            "evidence_role": "prospective primary external validation",
            "source_ref": f"codex/t0-transfer-r11b@{EXT_REF}",
            "verification_coverage": "immutable external verified (R13B/R13C)",
            "permitted_wording": "Readout-dependent interaction D reproduced prospectively on ds003768 B270.",
        },
        {
            "claim_id": "C02_ds007216_hist_single_seed",
            "estimand": "F1 A-C G diff & D(F1 vs C1, A vs C)",
            "value": f"A-C={r16c['historical_exploratory_arithmetic_check'] and r16cr['historical_r16c_anchors']['orig_k0']['F1_A_minus_C']:+.6f}; D={r16cr['historical_r16c_anchors']['orig_k0']['D_F1_C1_AC']:+.6f}",
            "population": "ds007216 v1.2.0 B360, 10 train core / 13 eval",
            "denominator": "n=13 eval, single design seed 20261222",
            "evidence_role": "historical single-seed reference (conditional)",
            "source_ref": "codex/t0-transfer@a825302:pilot/transfer/icme_r16c_audit/R16C_AUDIT_REPLAY_RECEIPT.json",
            "verification_coverage": "exhaustive 3,600/3,600 F1/C1 alpha + 210/210 sklearn",
            "permitted_wording": "Single-seed ds007216 reference yields F1 A=N9, C=N3, CV-1SE=N6; not robust to allocation re-draws.",
        },
        {
            "claim_id": "C03_ds007216_faithful_3seed_sensitivity",
            "estimand": "F1 A-C G diff & D under faithful nested R9B generator (seeds 42,1024,3407)",
            "value": f"alloc_only: A-C={a_sum['F1_A_minus_C_3seed_avg']['mean']:+.6f}, D={a_sum['D_F1_C1_AC_3seed_avg']['mean']:+.6f}; joint: A-C={j_sum['F1_A_minus_C_3seed_avg']['mean']:+.6f}, D={j_sum['D_F1_C1_AC_3seed_avg']['mean']:+.6f}",
            "population": "ds007216 v1.2.0 B360, fixed 10 train / 13 eval",
            "denominator": "n=13 eval (averaged across 3 matched seeds within participant)",
            "uncertainty": f"joint D 95% CI [{j_sum['D_F1_C1_AC_3seed_avg']['ci_low']:+.6f}, {j_sum['D_F1_C1_AC_3seed_avg']['ci_high']:+.6f}], p={j_sum['D_F1_C1_AC_3seed_avg']['p_t']:.3f}",
            "evidence_role": "retrospective faithful three-seed design sensitivity",
            "source_ref": "codex/t0-transfer@1d173e9:pilot/transfer/icme_r16cr/R16CR_SUMMARY.json",
            "verification_coverage": "EXHAUSTIVE 21,600/21,600 F1/C1 alpha + 4,680/4,680 pm_nmse (0.00e+00)",
            "permitted_wording": "Original single-seed contrast magnitude/sign is NOT robust across alternative valid nested AG(2,3) allocations.",
        },
        {
            "claim_id": "C04_temporal_null_delta_D_decomposition",
            "estimand": "delta_D = D_restricted - D_orig = delta_F1 - delta_C1",
            "value": f"joint mean: delta_D={j_pool['delta_D']['mean']:+.6f}, delta_F1={j_pool['delta_F1']['mean']:+.6f}, delta_C1={j_pool['delta_C1']['mean']:+.6f} (descriptive C1 share {j_pool['descriptive_signed_C1_share']:.1%})",
            "population": "ds007216 B360 corrected faithful designs (6 seed x cond runs)",
            "denominator": "6/6 D increases; 4/6 signed F1 increases; 4/6 abs F1 increases; 6/6 C1 decreases; 6/6 prefs persist",
            "evidence_role": "exploratory temporal-null mechanism attribution",
            "source_ref": "pilot/transfer/icme_r16d/R16D_DELTA_D_DECOMPOSITION.csv",
            "verification_coverage": "exact algebraic identity <= 1e-13 across all 6 runs",
            "permitted_wording": "D increases in 6/6 shifted runs, driven descriptively (~89% in joint average) by C1 DeltaG decreases rather than uniform F1 increases.",
        },
        {
            "claim_id": "C05_usefulness_coverage",
            "estimand": "4-criteria complete predictive usefulness & beats-zero point estimate",
            "value": "historical: 0/90 complete, 1/90 beats zero; faithful 3-seed: 0/360 complete, 0/360 beats zero",
            "population": "ds007216 B360",
            "denominator": "90 historical cells; 360 corrected seeded cells",
            "evidence_role": "absolute usefulness control",
            "source_ref": "pilot/transfer/icme_r16d/R16D_SEEDED_USEFULNESS.csv",
            "verification_coverage": "exhaustive checkpoint replay",
            "permitted_wording": "All displayed historical and seeded ds007216 configurations underperform the zero predictor in complete usefulness (0/90, 0/360).",
        },
        {
            "claim_id": "C06_synthetic_useful_reversals",
            "estimand": "Stringent useful reversals across 6 pairs from 3 distinct synthetic settings",
            "value": "6 reversal pairs from 3 distinct synthetic settings",
            "population": "synthetic benchmark (R12I-V)",
            "denominator": "6 pairs / 3 distinct teacher-SNR settings",
            "evidence_role": "synthetic existence proof of useful readout-induced reversals",
            "source_ref": "pilot/transfer/icme_r16a/FIG3_SYNTHETIC_REVERSALS_REGRET.csv",
            "verification_coverage": "verified R12I-V + R16A replay",
            "permitted_wording": "Useful readout-induced reversals occur even when models beat zero, demonstrated across 6 pairs from 3 distinct settings.",
        },
        {
            "claim_id": "C07_exclusions_and_negative_findings",
            "estimand": "Scope boundaries & negative mitigation result",
            "value": "NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC (R12G); no universal pretraining/acquisition advantage; no pooling across 4 heterogeneous cohorts",
            "population": "all 4 real cohorts + R12G mitigation search",
            "denominator": "N/A",
            "evidence_role": "explicit scope exclusion",
            "source_ref": f"codex/t0-transfer-r11b@{EXT_REF}",
            "verification_coverage": "frozen immutable record",
            "permitted_wording": "Preserve separate cohort reporting, negative R12G qualification, and conditional n=13 ds007216 inference.",
        },
    ]

    ledger = {
        "schema": "icme-r16d-final-claim-to-evidence-ledger-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "classification": "MANUSCRIPT_READY_WITH_EXCLUSIONS",
        "master_seeds": [42, 1024, 3407],
        "historical_random_init_seeds": [11, 23, 47, 89, 137],
        "claims": claims,
    }
    (HERE / "R16D_CLAIM_TO_EVIDENCE_LEDGER.json").write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Additive claim erratum correcting R16C-R's wording
    erratum = """# ICME-R16D Additive Claim Erratum

Corrects phrasing in `pilot/transfer/icme_r16cr/FINAL_R16CR_REPORT.md` (preserved unchanged):

1. **Exact temporal-shift counts (restricted `k=9..111` vs original `k=0`):**
   - `D = DeltaG_F1 - DeltaG_C1` increases in **`6/6`** corrected design-seed runs.
   - Signed `DeltaG_F1` increases in **`4/6`** runs (NOT 6/6).
   - Absolute `|DeltaG_F1|` increases in **`4/6`** runs.
   - `DeltaG_C1` decreases in **`6/6`** runs.
   - Original expected-loss preferred labels persist in **`6/6`** runs; individual-shift preference frequencies remain variable.
2. **Joint three-seed `delta_D = delta_F1 - delta_C1` (descriptive decomposition, not causal):**
   - `delta_D` = `+0.001402`, `delta_F1` = `+0.000154`, `delta_C1` = `-0.001248`.
   - The `~89.0%` signed `C1` contribution is strictly descriptive arithmetic.
3. **Seeded usefulness:** `0/360` beat zero at point estimate and `0/360` pass complete 4-criteria usefulness (historical: `1/90` beats zero at point estimate, `0/90` complete usefulness).
4. **Independent verification scope:** Prior `R16C-R` receipt covered `1,080` allocations, `24` `sklearn` cases, `16` summary cells, and sampled FFT parity. `ICME-R16D` upgrades this to **exhaustive `21,600/21,600` `F1/C1` penalty selection verification** and **`4,680/4,680` participant-level NMSE verification (`max_err = 0.00e+00`)**.
"""
    (HERE / "R16D_CLAIM_ERRATUM.md").write_text(erratum, encoding="utf-8")

    # Booktabs LaTeX Tables (no internal stage codes!)
    t1 = r"""\begin{table*}[t]
\centering
\caption{Summary of real EEG--fMRI cohorts, experimental roles, budgets, and key allocation-interaction findings. Heterogeneous cohorts are never pooled.}
\label{tab:cohorts}
\small
\begin{tabular}{@{}lllll@{}}
\toprule
Cohort & Role & Train / Eval ($n$) & Budget \& Arms & Key Finding \\
\midrule
VU Resting (NeuroBOLT) & Discovery (LOO) & 12 LOO (10 closed) & B360; N3/N6/N9 & Directional readout dependence \\
ds007216 (quasi-rest) & Ext. ref. + 3-seed audit & 10 core / 13 eval & B360; N3/N6/N9 & Sensitive to alloc./CV seed; 0/90 useful \\
ds003768 (rest run-2) & Prospective primary & 10 train / 12 eval & B270; N3/N6/N9 & Primary $D>0$ replicated prospectively \\
ds002725 (music) & Exploratory ext. & 6 train / 5 eval & B360/B180; N3/N6 & Exploratory; min.\ sign-flip $p=0.0625$ \\
\bottomrule
\end{tabular}
\end{table*}
"""
    t2 = rf"""\begin{{table}}[t]
\centering
\caption{{Design sensitivity of frozen CBraMod ($F_1$) vs.\ band-power ($C_1$) on ds007216 B360 ($n=13$ evaluation participants). Between-seed SD is reported separately from participant 95\% CIs.}}
\label{{tab:robustness}}
\scriptsize
\begin{{tabular}}{{@{{}}lrrl@{{}}}}
\toprule
Design & $F_1$ $\Delta G_{{A-C}}$ & $D$ (mean, 95\% CI) & Prefs (A/C/1SE) \\
\midrule
Historical (1 seed) & $+0.00433$ & $+0.00840$ [$+0.00553,+0.01128$] & N9/N3/N6 \\
CV-only (3 seeds) & $+0.00233$ & $+0.00618$ [$+0.00352,+0.00883$] & N6/N3 (3/3) \\
Alloc-only nested & ${a_sum['F1_A_minus_C_3seed_avg']['mean']:+.5f}$ & ${a_sum['D_F1_C1_AC_3seed_avg']['mean']:+.5f}$ [${a_sum['D_F1_C1_AC_3seed_avg']['ci_low']:+.5f},{a_sum['D_F1_C1_AC_3seed_avg']['ci_high']:+.5f}$] & N3/N3 (2/3) \\
Joint nested & ${j_sum['F1_A_minus_C_3seed_avg']['mean']:+.5f}$ & ${j_sum['D_F1_C1_AC_3seed_avg']['mean']:+.5f}$ [${j_sum['D_F1_C1_AC_3seed_avg']['ci_low']:+.5f},{j_sum['D_F1_C1_AC_3seed_avg']['ci_high']:+.5f}$] & N3/N3 (2/3) \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    (HERE / "TABLE1_COHORT_DESIGN.tex").write_text(t1, encoding="utf-8")
    (HERE / "TABLE2_DESIGN_ROBUSTNESS.tex").write_text(t2, encoding="utf-8")
    (HERE / "TABLE_COMBINED_COMPACT.tex").write_text(t1 + "\n" + t2, encoding="utf-8")
    print("[r16d-t3] Built ledger, erratum, and booktabs LaTeX tables.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
