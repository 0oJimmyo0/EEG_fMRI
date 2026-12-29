# P5-A — Proposed Statistical Analysis Plan (Internal Locked-Test Confirmation)

Status: **PROPOSED ONLY — NOT AUTHORIZED, NO TEST ACCESS OR SCORING.**
Prepared before any locked-test access for the protocol in
[P5A_PROPOSED_INTERNAL_PROTOCOL.md](P5A_PROPOSED_INTERNAL_PROTOCOL.md). It
freezes the primary condition, endpoint, inference reporting and honest
five-participant limitations before test outcomes exist. It does not alter
P1–P3/P4-B0 results or authorize execution.

## 1. Analysis unit, primary endpoint and frozen condition

- **Independent evaluation unit:** the **five locked-test participants**
  (`n=5`). Scans within a participant, the 12 draws, 4 training universes
  (overlapping discovery participants), 64 ROIs and temporal frames/windows are
  repeated/correlated measurements, never independent participants.
- **Primary condition:** `B=1440`, full-support placement, BIBD allocation,
  Arm A matched selected-alpha Ridge, `band_power` (BP) versus frozen
  pretrained pooled `pretrained_cbramod` (PT), across the four discovery
  training universes × 12 draws; training-only common-reference NMSE
  evaluation on the five locked-test participants/8 scans (protocol §2–§6).
- **Primary endpoint:**
  `I_confirm = mean_{t=1..5} I_t` with
  `I_t = [s(t,BP,9) − s(t,PT,9)] − [s(t,BP,3) − s(t,PT,3)]`,
  where `s(t,f,N) = mean_{u,d,scans(t)} mean_r(MSE_{t,f,N,u,d,r}/Var_{u,r})`,
  and `Var_{u,r}` is the training-only ROI variance from all scans of the 9
  outer-fit discovery participants in universe `u` (never test/development
  targets). Negative `I_confirm` has the discovery direction: N=9 relative to
  N=3 helps BP more than PT.
- **Prespecified controls/supporting analyses:** Arm C-fixed `rho=0.01` at
  B=1440 and both Arm A/C-fixed at B=720 with the identical primary endpoint;
  reported separately as controls/supporting, never promoted to rescue a
  failed primary condition.
- **Secondary metrics:** raw MSE, budget-local NMSE, Pearson r, prediction
  variance, bias, evaluation/training R², absolute allocation benefit
  `NMSE(N=3)−NMSE(N=9)` per representation, representation ranking at N=3 and
  N=9 and ranking reversal counts, achieved alpha/effective df, per-universe
  and per-draw descriptive values. These are descriptive and do not alter the
  primary classification.

## 2. Exact-test resolution with n=5 participants

- **Participant-level paired statistic:** test the five `I_t` values under a
  prespecified sign-flip/randomization test on the mean (or equivalent sum)
  of `I_t`: enumerate all `2^5 = 32` sign assignments; under the null of a
  symmetric distribution of participant interactions around zero (an
  assumption, not guaranteed by design):
  - **One-sided** p-value = fraction of sign-flipped means ≤ observed mean
    (small values favor negative interaction). Minimum attainable
    **p = 1/32 = 0.03125**, achieved only when all five observed participant
    interactions are negative and no sign-flipped mean ties/falls below the
    observed mean (for all five strictly negative, observed all-negative
    pattern is the unique minimum).
  - **Two-sided** p-value = fraction of sign-flipped means with absolute value
    ≥ |observed mean|. Minimum attainable **p = 2/32 = 0.0625**. Thus **no
    distribution-free exact two-sided sign-flip test can reach α=0.05 with
    n=5**, regardless of effect magnitude.
  - If four of five participants are negative (one positive), flipping the
    positive term to negative yields a strictly more negative mean than
    observed, so the one-sided p is at least `2/32 = 0.0625`; **4/5 negative
    cannot reach one-sided α=0.05 under the exact sign-flip test either**.
    Only 5/5 negative can reach one-sided p=0.03125; it remains 0.0625
    two-sided.
- **Attainable exact resolution summary:** sign patterns `32`; one-sided
  minimum `0.03125`; two-sided minimum `0.0625`; attainable participant
  negative counts are `0..5`; exact p-values are discrete in multiples of
  `1/32` (one-sided) or `2/32` (two-sided for symmetric statistics). No
  permutation of scans/windows/ROIs/universes/draws can increase participant
  resolution because those units are nested/repeated within the five
  participants.
- **Participant bootstrap limitation:** a nonparametric bootstrap resampling
  participants with replacement has only `C(2n−1, n)=C(9,5)=126` distinct
  resample multisets (even before ordering multiplicities). Percentile
  intervals are correspondingly discrete/coarse, endpoints are order
  statistics of the five observed interactions, and nominal 95% coverage is
  not reliably achievable/calibrated with n=5. Bootstrap intervals are
  **descriptive only**, not a confirmatory criterion; do not use
  “bootstrap CI excludes zero” as confirmation. A parametric paired-t 95% CI
  (`df=4`) may be reported with explicit normality/independence-of-training-
  universes assumptions and quantization caveats, not as distribution-free
  proof.
- **No adequate-power claim:** the five locked-test participants are a small
  same-cohort held-out sample; this design is **not** adequately powered for
  robust confirmatory population inference. A paired-t planning proxy using
  the P3 participant-level interaction SD median (`0.03752`, same-cohort
  planning proxy only, not an external effect estimate) gives for n=5:
  - two-sided α=.05 `t_crit(df4)=2.776`, 80%-power minimum detectable effect
    ≈ **0.0631**; nominal power at |I|=0.01/0.02/0.03/0.04/0.05 ≈
    7.5%/15.3%/28.1%/44.4%/61.4%;
  - one-sided α=.05 `t_crit(df4)=2.132`, 80%-power MDD ≈ **0.0510**; power at
    0.01–0.05 ≈ 14.2%/26.2%/43.7%/62.6%/78.7%;
  - expected two-sided 95% t-CI full width at that proxy SD is ≈ **0.0932**
    (half-width ≈0.0466), larger than the historical practical threshold
    0.01 and comparable to the discovery effect (~0.04).
  These are planning proxies only; true train-pool and participant variability
  are not represented by independent normal theory. Do not claim adequate
  statistical power from n=5.
- **Exact-test power intuition:** under a simple sign model where each of five
  independent participants has negative probability `p_neg`, probability all
  five are negative (`p_neg^5`) is `0.168` at 0.7, `0.328` at 0.8, `0.590` at
  0.9, and `0.774` at 0.95; only the all-five-negative event can meet exact
  one-sided α=0.05. Two-sided exact α=0.05 is unattainable at n=5.

## 3. Prespecified primary criterion and classification (bounded internal)

Because two-sided exact α=0.05 is unattainable and the five participants are
same-cohort held-out rather than an external cohort, the confirmatory wording
must remain bounded:

**Primary decision ingredients (all reported regardless of outcome):**
1. direction `I_confirm < 0`;
2. practical magnitude `|I_confirm| ≥ 0.01` (same historical practical
   threshold; not lowered);
3. participant consistency: count of negative `I_t` among 5, all five
   anonymized sorted values, mean/median/SD/range and leave-one-participant-
   out mean range;
4. exact sign-flip inference: one-sided p (min 0.03125) and two-sided p (min
   0.0625), with symmetry/null caveat;
5. t-based 95% CI (df=4) and participant-bootstrap descriptive interval
   (126-resample limitation), both explicitly labeled non-confirmatory.

**Predeclared classification:**
- **`INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED`** only if
  `I_confirm < 0`, `|I_confirm| ≥ 0.01`, **all 5/5** participant interactions
  are negative, and one-sided exact sign-flip `p = 0.03125` (equivalently
  `<0.05`). Even then, state: same NeuroBOLT cohort, n=5, discovery-informed
  condition selection, exact two-sided `p=0.0625`, no external-cohort or
  population-level confirmation and no adequate-power claim.
- **`DIRECTIONAL_UNDERPOWERED_OR_DESCRIPTIVE`** if the point estimate is
  negative (including 4/5 negative or smaller magnitude) but the bounded
  confirmation conditions above are not all met; report exact p and CIs; no
  confirmed claim.
- **`NON_REPLICATION_OR_FAILURE`** if `I_confirm ≥ 0`, or `|I_confirm| < 0.01`,
  or participant consistency is clearly opposite/contradictory (e.g. ≤3/5
  negative); report all values and do not rescue with controls/secondary
  metrics.
- **`TECHNICAL_INVALID_OR_BLOCKED`** if predeclared technical QA/readiness/
  evaluation-isolation/replay fails; stop/review without outcome-based
  exclusions or retuning.

**Control/supporting conditions (Arm C-fixed, B=720)** are reported with the
same metrics/exact p values but are descriptive robustness/sensitivity only;
they cannot change the primary classification. Do not multiplicity-adjust
post hoc selective claims or report only favorable controls.

## 4. Secondary aggregation, uncertainty and reporting rules

- Report per-participant anonymized sorted `I_t` and condition NMSEs (no test
  participant IDs, scan IDs, raw arrays, predictions or private manifests in
  Git); report per-universe range (4 universes), per-draw distribution (12
  draws), scan-macro within participant and participant-macro across 5.
- Training-universe variation is conditional on fixed train participants and
  fits; universes overlap and are not independent training replicates. Do not
  use draws/universes/scans/ROIs/windows as independent significance units.
- Report all outcomes and failure categories as frozen; no post-test condition
  change, no exploratory sweep, no test-based exclusion/replacement, no
  development-role use, and no claim of external cohort generalization or
  adequate power.
- Independent post-verification must replay allocations, fits, alpha/
  complexity selections, common-reference invariance, predictions, metrics,
  exact tests and privacy/isolation checks before any result is accepted.
