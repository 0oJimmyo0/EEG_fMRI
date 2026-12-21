# P7-A2-P — Statistical Design and Operating-Characteristic Simulations

Status: **prospective statistical design and synthetic operating-characteristic assessment only; no outcome access, participant data, model fitting or real-data execution.** Script `p7a2p_stats_sim.py`; inputs/results `P7A2P_STATISTICAL_OC_RESULTS.json`; independent checks in `p7a2p_verify.py`. Frozen proposed pilot config pins all parameters. Historical P4/P6 thresholds and G/I definitions are preserved; no threshold is weakened for projected power.

## 1. Design A preservation and observation-count vs duration-matched separation

Primary Design A (preserved; **not authorized for execution**):

- **Budget/frames:** B1440, N3=480, N6=240, N9=160 frames/participant/condition; exact equality 3×480 = 6×240 = 9×160 = 1440; N3:N6:N9 = 6:3:2.
- **Support:** **S = 501 contiguous valid frames per eligible participant scan** (P6-B1 support contract; 480-frame N3 allocation placed within 501 support positions via frozen common-quantile manifest; evaluation on all 501 frames). Under frozen AAS `(4,4)` rule and 16-s pre-trigger history at TR 1.94 s: `max_possible = V_saved − 8 − ceil(16/1.94) = V_saved − 17`; for expected V=661 saved volumes → **644 max possible**; minimum saved volumes for S=501 is **518**; expected slack 143 frames. (If a future versioned gradient window changes to `(8,8)`, min saved volumes becomes 526 and max becomes 636; support arithmetic must be updated prospectively.)
- **Representations prioritized:** C1 (`C1_ORDERED4_19CH`, reference), C2 (`C2_ORDERED4_19CH`), F1 CBraMod (`CBRA_MOD_ORDERED4_800`), F2 LaBraM Base (`LABRAM_ORDERED4_800`), frozen P6-A1 Track A contracts; M1/M2 lower priority with preserved coordinate/noncommercial/native gates; F3/F4 blocked.
- **Primary family (proposed):** 3 one-sided negative contrasts `r ∈ {C2, F1, F2}` vs C1 reference at the primary budget B1440. M1/M2 or B720/B360 are not silently added; if added, multiplicity family must be expanded prospectively (m=5 or 6/10 sensitivity reported).
- **Metrics preserved:** participant-macro/ROI-macro common-reference NMSE (training-universe common ROI variance `Var_{u,k}` evaluator-only, never in fitting/scaling/selection), raw MSE, Pearson r, evaluation R², bias, prediction variance, MSE decomposition, budget-local NMSE; `G_r(1440)=NMSE_r(N3)−NMSE_r(N9)`, `I_r(1440)=G_r(1440)−G_C1(1440)`; negative I = smaller diversity benefit vs C1, not better absolute prediction/causal.
- **Design A exact observation-count vs duration-matched sensitivity (separately verified):**

| Aspect | Primary: exact observation-count | Sensitivity: duration-matched (secondary, not confirmation) |
|---|---|---|
| Budget / frames | B=1440; N3/N6/N9 = 480/240/160 frames | Exact equal integer budget nearest historical duration ratio: **B_dm=1566; N3/N6/N9 = 522/261/174** |
| Per-arm duration at native TR 1.94 s | N3 931.2 s, N6 465.6 s, N9 310.4 s (all ~7.6% shorter than historical 2.1 s durations) | N3 1012.68 s, N6 506.34 s, N9 337.56 s (+0.464% vs historical 1008/504/336 s) |
| Why not exact 1440 duration match? | Native TR is 1.94 s, not historical 2.1 s; exact frame count preserves supervision observation count but changes temporal span | Historical duration ratio gives non-integer 519.59/259.79/173.20 frames; exact equal budget divisible by LCM(3,6,9)=18 nearest is 1566; total budget changes +8.75%, integer mismatch would be ~0.19% otherwise |
| Support requirement | S=501 contiguous (min V=518 for `(4,4)`, V=661 expected max644) | Proposed **S_dm=560** contiguous evaluation/placement support (max arm 522 leaves 39 placement offsets; min V=577 for `(4,4)`; V=661 expected max644, slack 67 over S_dm) |
| Scientific status | Primary Design A; exact frame count, different temporal span vs historical TR2.1 | Sensitivity only; changes budget, frame counts, temporal span, support/eval length; never substitutes for primary or called exact B1440 confirmation; report only if separately predeclared and powered |

**Interpretation:** TR 1.94 s is a genuine dataset difference. Exact observation-count replication preserves number of supervised frames per allocation but changes wall-clock duration/autocorrelation; duration-matched sensitivity restores wall-clock duration at cost of changed budget/support. Both must be reported with support attrition separately; neither is conflated with historical TR2.1 duration-matched replication.

## 2. Independent audit of P7-R0 power and multiplicity calculations (consistent conventions)

**Audit findings:**

1. **P7-R0 single-contrast exact MDD values verified:** two-sided 95% CI upper bound <0 (one-sided α=.025), 80% power, exact noncentral-t at `n_eval=10/12/15/20/25/30`, SD .0375: 0.0374 / 0.0333 / 0.0292 / 0.0248 / 0.0219 / 0.0198 (matches P7-R0 table). Normal approximation used in earlier P4 SAP would give 0.0332 / 0.0303 / 0.0271 / 0.0235 / 0.0210 / 0.0192, understating exact-t MDD by ~10–12% at small n; exact-t is correct for unknown participant SD.
2. **P7-R0 Holm multipliers were inconsistent:** P7-R0 listed multipliers vs single contrast using **normal approximation** (`z_{1-α/m}+z_{.8}` = 1.06 for m=3, 1.13 m=5, 1.22 m=10) while single-contrast MDD used exact noncentral t. Under consistent exact-t convention (one-sided α=.05/m first step, df=n−1), exact Holm m=3 first-step noncentrality / MDD multiplier vs exact single contrast is:
   - n=10: δ 3.413, multiplier **1.084**; n=12: 3.321, **1.079**; n=15: 3.238, **1.074**; n=20: 3.161, **1.070**; n=25: 3.119, **1.068**; n=30: 3.092, **1.067**.
   So exact Holm m=3 multiplicity cost is ~7–8%, not ~6%; P7-R0 power table did not include multiplicity, directional consistency, practical magnitude threshold, or conjunction; it was an optimistic single-contrast guide only.
3. **Significance-convention consistency adopted here:** Preserve P4/P6 criteria under one coherent parametric family: participant-level `I_i`; one-sided paired-t p-values with df `n_eval−1`; Holm-Bonferroni step-down at FWER 0.05 across fixed primary family m=3; nominal two-sided 95% paired-t CI (`mean ± t_{0.975,df}·s/√n`) upper bound <0; practical absolute magnitude **|I|≥0.01**; directional consistency **≥75%** of evaluation participants negative (ceil(0.75 n_eval)); sign negative. Exact sign-flip test (P6 style) is reported as sensitivity: exact enumeration feasible for `n_eval≤20` (up to 2^20=1,048,576 sign assignments), and for `n_eval>20` exact enumeration is infeasible; primary parametric paired-t/CI convention applies at all n_eval and exact sign-flip is not primary beyond 20 (stated deviation from P6's 12-participant exact sign-flip). Bootstrap percentile CI descriptive. All criteria must hold jointly for confirmation; this is conservative and consistent, not a lowered threshold.
4. **Thresholds are not weakened:** |I|≥0.01, ≥75% negative, 95% CI upper<0 and Holm FWER .05 are retained. At true effect exactly 0.01, power is mathematically attenuated by the point-estimate magnitude criterion (roughly half of replicates have |mean|<0.01 even when true=0.01); this is an honest limitation, not a reason to lower the threshold.

## 3. Complete confirmation-rule operating characteristics (Monte Carlo)

`simulate_rule`: 5,000 replicates/cell; m=3 contrasts with equicorrelation 0 (primary table); each replicate draws `n_eval` independent participant-level interactions per contrast from multivariate normal with SD σ and true mean −|effect| (negative direction); computes mean, sample SD, one-sided paired-t p, Holm adjusted p, nominal 95% CI upper bound, fraction negative, practical magnitude; confirmation = all five criteria jointly. Family power `any` = at least one confirmed when all m contrasts have same true effect; per-contrast power = probability a specific contrast confirms. Global-null family-wise error at σ=.0375, n=12, m=3 = **0.045** (Monte Carlo; ≤0.05, with single-contrast no-multiplicity 0.022 due to additional criteria).

**Selected cells, SD=0.0375, m=3, independence:**

| True |I| | n_eval | Per-contrast power | Family power (any of 3, equal effects) | Sign negative | ≥0.01 magnitude | ≥75% negative | CI upper<0 | Holm p≤.05 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 12 | 0.015 | 0.045 | 0.506 | 0.355 | 0.076 | 0.026 | 0.017 |
| 0.01 | 12 | 0.096 | 0.250 | 0.822 | 0.538 | 0.235 | 0.133 | 0.108 |
| 0.02 | 12 | 0.325 | 0.662 | 0.967 | 0.819 | 0.498 | 0.392 | 0.379 |
| 0.03 | 12 | 0.651 | 0.941 | 0.997 | 0.968 | 0.763 | 0.711 | 0.760 |
| 0.04 | 12 | 0.887 | 0.998 | 1.000 | 0.997 | 0.924 | 0.921 | 0.957 |
| 0.05 | 12 | 0.975 | 1.000 | 1.000 | 1.000 | 0.981 | 0.986 | 0.996 |

**At effect 0.03, per-contrast power (family power in parentheses) by n_eval × SD:**

| n_eval | SD .025 | SD .030 | SD .0375 | SD .050 |
|---:|---:|---:|---:|---:|
| 10 | 0.877 (0.997) | 0.733 (0.974) | 0.527 (0.873) | 0.324 (0.663) |
| 12 | 0.944 (1.000) | 0.841 (0.994) | 0.651 (0.941) | 0.404 (0.752) |
| 15 | 0.913 (1.000) | 0.786 (0.990) | 0.593 (0.927) | 0.357 (0.726) |
| 20 | 0.977 (1.000) | 0.914 (1.000) | 0.755 (0.983) | 0.486 (0.858) |
| 30 | 0.983 (1.000) | 0.909 (0.999) | 0.706 (0.975) | 0.391 (0.774) |

- **Effect 0.01 is severely underpowered:** at n_eval=12, SD .0375 per-contrast power 0.096 (family 0.25); at n_eval=20, SD .0375 per-contrast power 0.099 (family approximate 0.27; exact full table in JSON); even n_eval=30 does not approach reliable 80% power at 0.01. Non-significance at 0.01 is inconclusive/underpowered, not absence.
- **Correlated-family sensitivity (positive correlation due shared C1 reference):** n=20, SD .0375, effect .03, m=3: per-contrast power ~0.759 (ρ=.3) and ~0.754 (ρ=.5), family power 0.967 / 0.948 (vs 0.755 / 0.983 at ρ=0); correlation slightly raises family-any but does not rescue per-contrast underpowered 0.01 settings. Full correlated cells in JSON.
- **m=5 sensitivity (M1/M2 added to primary):** n=12, SD .0375, effect .03 → per-contrast 0.628, family 0.979; effect .02 → 0.272 / 0.740; n=20 SD .0375 effect .03 → 0.753 / 0.999. Adding hypotheses lowers per-contrast power; M1/M2 should remain secondary/descriptive unless family explicitly expanded.
- **Practical threshold behavior:** the `|I|≥0.01` point-estimate rule creates low power near 0.01; a future external protocol cannot claim robust 0.01 detection with realistic n=10–30. Preserve threshold and report precision/CI; larger evaluation pools (possible up to ~37 from 47 remaining if attrition low) meaningfully improve precision for 0.02–0.04 effects.

## 4. Uncertainty conditional on the shared training core and population-inference limits

Design uses 10 training-core participants in **10 leave-one-core-out universes of 9 participants** (overlapping: each universe shares 8/9 with another? More precisely any two universes share 8 of 9 training participants and all come from the same 10 core individuals). Evaluation participants are independent and untouched, but the training-core random effect is shared across all evaluation participants and across all contrasts/folds. All 10 universes share the same 10 individuals; their spread measures within-core influence, **not** training-core sampling uncertainty.

Hierarchical simulation (`sigma_eval`=0.0375 at evaluation-participant level, shared training-core random effect SD `sigma_core`, 20,000 replicates; target population mean = 0):

| n_eval | core SD | Conditional 95% CI halfwidth (mean) | Coverage of population mean | Coverage of conditional-on-core cohort mean | Core share of total SD |
|---:|---:|---:|---:|---:|---:|
| 12 | 0.00 | 0.0233 | 0.950 | 0.950 | 0.00 |
| 12 | 0.01 | 0.0233 | 0.864 | 0.949 | 0.68 |
| 12 | 0.02 | 0.0232 | 0.687 | 0.950 | 0.88 |
| 12 | 0.03 | 0.0232 | 0.529 | 0.951 | 0.94 |
| 20 | 0.00 | 0.0173 | 0.952 | 0.952 | 0.00 |
| 20 | 0.01 | 0.0174 | 0.810 | 0.952 | 0.77 |
| 20 | 0.02 | 0.0173 | 0.571 | 0.948 | 0.92 |
| 20 | 0.03 | 0.0174 | 0.423 | 0.948 | 0.96 |

**Interpretation and required reporting:**

- The conditional 95% paired-t/CI interval covers the **conditional cohort mean given the frozen training core** (~95% regardless of core variance), but severely undercovers a **population/superpopulation** mean when training-core variance is non-negligible (coverage drops to 86%/69%/53% for core SD .01/.02/.03 at n=12). Planning assumptions cannot estimate `sigma_core` from external data before execution.
- Therefore claims must be explicitly **conditional on the frozen 10-participant training core and external cohort**; no population-level generalization claim is authorized from one training core. Report: participant-level CI (primary conditional), leave-one-evaluation-participant-out range, training-universe individual estimates/range/dispersion (descriptive overlapping, not independent), hierarchical sensitivity interval/bootstrap (e.g., variance-component sensitivity / resampling universes and evaluation participants jointly, clearly labeled non-confirmatory), and sensitivity across core SD scenarios. Do not treat universes/folds/draws as independent replicates or compute population CI from pseudo-replication.
- Predeclared primary inference remains participant-level conditional on frozen training-core fits; final wording must never state population-level precision as if training-core uncertainty were captured.

## 5. Attrition scenarios and deterministic role/replacement/exclusion rules

**Attrition (not treating three pilots as cohort evidence):** technical pilots are exposed/withheld from primary roles; candidate cohort = remaining **47** nominal participants (if technical pilots were permitted in training core under a different frozen rule, pool=50; this protocol withholds pilots from primary roles). Require ≥20 eligible (10 training-core + ≥10 untouched eval).

| p_elig (per remaining participant) | P(eligible ≥20 of 47) | E[eligible] | Conditional E[eval = eligible−10] |
|---:|---:|---:|---:|
| 0.30 | 0.046 | 14.1 | 10.9 |
| 0.40 | 0.414 | 18.8 | 12.0 |
| 0.50 | 0.879 | 23.5 | 14.3 |
| 0.60 | 0.995 | 28.2 | 18.3 |
| 0.70 | 1.000 | 32.9 | 22.9 |
| 0.80 | 1.000 | 37.6 | 27.6 |
| 0.90 | 1.000 | 42.3 | 32.3 |
| 0.95 | 1.000 | 44.65 | 34.6 |

- Even if 3/3 technical pilots pass, one-sided 95% Clopper-Pearson lower bound for p_elig is only **0.368** (two-sided 0.292); pilot success tests pipeline, not cohort eligibility. At p_elig=0.4, P(≥20 of47)=0.414; at p=0.5 =0.879. Full cohort pre-outcome eligibility QC (metadata/payload technical rules only, no outcomes) is mandatory; if realized eligible <20 → STOP; do not relax support/channel criteria or use technical-pilot outcomes to rescue.
- Attrition causes (pre-outcome, deterministic): missing/corrupt/unallowlisted files, required-19 missing/flatline/nonfinite, unresolved alignment/dummy ambiguity, contiguous valid support <S (501 primary), insufficient scan; no interpolation; all exclusions recorded with reason; no outcome-based exclusion/replacement.

**Deterministic pilot/role/replacement rules (frozen before any payload/outcome):**

1. **Technical pilots (P7-A2-E, exactly 3):** sort the public provider participant IDs from the pinned dataset manifest; order by `SHA-256("p7a2p-pilot|20261221|" + participant_id)` ascending; select first 3 distinct participants; select resting-state run (verify single rest run; if multiple runs, deterministic metadata-only rule must be predeclared before payload—do not pick by signal/outcome). They are technical-pilot exposed, permanently ineligible for untouched evaluation, withheld from primary training/eval.
2. **Pilot reserve/replacement:** next 3 participants in the same hash order form a reserve list. Replacement of a pilot is allowed only for predeclared **protocol/asset acquisition failure** (missing/unallowlisted file, checksum/size failure, no resting run, unresolvable file corruption) before any methodological evaluation; the failed pilot remains exposed/excluded. Methodological/QC failure (flatline, support<501, artifact/synthetic gate failure, ambiguity) triggers **STOP**, not replacement/tuning. No replacement after technical or outcome access beyond these predeclared asset failures; max 3 reserves; if exhausted STOP.
3. **Cohort eligibility:** after Gate 0 access/DUA and payload acquisition (future authorization), apply frozen pre-outcome technical eligibility rules to all 47 non-pilot participants: exact required-19 present/nonfinite-free/nonflatline, unique alignment/dummy resolution, support ≥S=501 under frozen preprocessing/QC, file/checksum integrity. No BOLD target values/outcomes inspected. Excluded participants logged with reason; no interpolation; no replacement using outcomes.
4. **Roles:** among eligible participants (must be ≥20; if <20 STOP), sort by `SHA-256("p7a2p-role|20261221|" + participant_id)` ascending; first **10** = training-core participants; remaining **all** = untouched evaluation participants (`n_eval = E−10 ≥10`); technical pilots excluded. Roles frozen privately and anonymized publicly before outcome access. Training core yields 10 leave-one-core-out 9-participant universes; evaluation participants never enter allocation/scaling/PCA/alpha selection/common-reference variance.
5. **Scan selection:** one resting-state scan per participant; if multiple sessions/runs ever exist, predeclare deterministic metadata-only rule (e.g., earliest run-1 by metadata) before payload/outcome; no concatenation across runs; no scan choice by outcome.
6. **Exclusion/replacement after outcome access:** prohibited. No replacement of evaluation participants based on outcome; no changing pilot/role exclusions after outcomes. All excluded participants/failed attempts reported.

## 6. Claims requiring matched random encoders

- **Bundled representation-family allocation interaction:** C2 vs C1, F1 CBraMod vs C1, F2 LaBraM vs C1 at B1440 can be tested without random encoders; claims limited to differences between **bundled frozen representation-family pipelines** (architecture + pretraining + pooling + preprocessing + readout) in representation-dependent supervision allocation. No causal pretraining claim.
- **External pretraining-specific claim requires matched fully random architecture-matched encoders** for F1 CBraMod and F2 LaBraM Base on the same external cohort, allocations/manifests, preprocessing/pooling/precision/readout and seeds `[11,23,47,89,137]` (P6-C scheme). Participant-level aggregation averages seeds within participant first; seeds are repeated initialization controls, **not** biological replicates; report all seeds, per-seed range/leave-one-seed-out, no seed selection and never `n=60` p-values. Without external random controls, no F1/F2 pretraining-specific advantage claim; P6-C discovery random-control results remain discovery-only.
- M1 UBM/M2 Brain-OF lower priority and not in primary family; any claim requires their gates/controls; F3/F4 remain blocked; C1/C2 have no pretraining attribution.

## 7. Interpretation of inconclusive results and reviewer-facing limitations

- If any criterion fails (CI upper≥0, Holm p>0.05, <75% negative, |I|<0.01), result is reported as directional/underpowered/mixed/not confirmed with exact estimates, CIs, participant values, and operating characteristics; never as absence/equivalence and never rescued by lowering thresholds, changing budget/support, or switching primary family.
- Small evaluation n and shared training core limit precision; even at n_eval=20 a 0.02 effect has modest power (per-contrast 0.582 at SD .030 and 0.397 at SD .0375; n_eval=12: 0.480 / 0.325); report MDD and CIs transparently. Note the integer ceiling of the ≥75% directional-consistency criterion (`ceil(0.75 n_eval)/n_eval`) creates discrete non-monotonic power across n_eval (e.g., 15/20=75.0% at n=20 vs 23/30=76.7% at n=30), which the complete-rule simulation reflects; this is preserved, not adjusted post hoc.
- Temporal autocorrelation/full-record preprocessing/overlap: participant-level inference uses participants; ESS/frames/ROIs/draws/seeds never inflate n; report ESS and full-record dependence.
- Dataset-specific: one external cohort/TR/state/preprocessing; replication across cohorts required for broader transportability; duration-matched sensitivity is secondary and changes budget/support.
- Practical relevance: B1440 comparison is observation-count matched at TR1.94 (shorter wall-clock duration than historical 2.1 s); duration-matched sensitivity requires B_dm=1566/S_dm=560 and is not primary; report both support gates separately.
