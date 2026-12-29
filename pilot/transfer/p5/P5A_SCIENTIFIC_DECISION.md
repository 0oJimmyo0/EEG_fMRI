# P5-A — Scientific Decision

Status: **P5-A COMPLETE — preparation and read-only audit only. STOP after
P5-A; await separate explicit reviewer authorization for P5-B.** No locked or
development NeuroBOLT data, ds006040 payload, private/acm-sealed data, feature
or target extraction, role release, fitting, outcome scoring, GPU/Slurm job or
new checkpoint occurred. P4-S0 NO-GO is preserved under current authorization;
all previous qualification decisions/receipts and historical artifacts remain
untouched.

## 1. Decision in one paragraph

P5-A finds that a **frozen NeuroBOLT locked-test internal confirmation
(Strategy A, proposed P5-B)** is the only currently feasible next executable
stage that adds prospective held-out participant evidence without violating
current authorization: the immutable role split (12 training/15 scans, 5
exposed development/6 scans, 5 locked-test/8 scans) and P0 role manifest are
documented, no authorized/recorded prior experiment accessed locked-test
outcomes, and the P0/P3 feature/target/role contracts can be reproduced from
pinned official code/checkpoints/release arrays with fresh readiness receipts
and zero new training/checkpoints. The five locked-test participants are
**not** an independent external cohort and are severely underpowered for
population inference: exact sign-flip minimum one-sided p is 0.03125 only when
all five participant interactions are negative, two-sided minimum p is 0.0625
(α=.05 two-sided unattainable with n=5), nonparametric bootstrap has only 126
distinct resamples and is coarse/descriptive, and the P3-SD planning proxy
gives two-sided 80%-power MDD ≈0.0631 (power ≈28% at 0.03 and ≈44% at 0.04).
The primary condition is discovery-informed (B=1440, full-support, BIBD, Arm A
selected-alpha, band power vs pretrained CBraMod) and any positive result must
be bounded as internal held-out directional confirmation, not external
validation or adequate-power proof. Strategy B (conditional ds006040 external
validation using 10 training-core from 16 previously exposed + ≥10 untouched
evaluation from 12 sealed) remains non-executable under current authorization:
P4-S0 NO-GO stands, committed ACM docs show deterministic/nonrandom ID-order
selection, the 12 sealed participants have no established active committed ACM
MM scientific need but remain sealed by policy and require explicit release plus
fresh Q0/Q1 technical qualification and matched 19-channel discovery bridge; it
has tight ≤2/12 sealed attrition tolerance and nonrandom selection-bias limits.
Strategy C (discovery-only ICME submission with transparent limitations) is the
zero-cost fallback if locked-test authorization is withheld or internal
confirmation is deferred; it cannot claim held-out/external confirmation.
**Recommendation: authorize P5-B bounded one-shot internal locked-test
confirmation with the exact caps/conditions below; stop after P5-A.**

## 2. What is established by P5-A

- **Role/exposure:** immutable participant-disjoint split and P0 role-manifest
  digest verified from committed docs; development is historically exposed and
  excluded; no committed/authorized prior experiment accessed locked-test
  outcomes (residual limitation: unlogged private access cannot be proven absent
  from docs, so fail-closed lock/fresh authorization remains mandatory).
- **Feature/target contract:** P0/P3 project-matched release-direct contract
  (26 channels, 200 Hz, 16-s inclusive centered window, 0.5-Hz high-pass, 501
  support frames 33–533, 567 frames/scan, TR 2.1 s, 64 ordered DiFuMo ROIs,
  520-d band power, 800-d official pretrained CBraMod with verified checkpoint)
  is reproducible with pinned official sources/checkpoints and fresh receipt;
  exact paper-native reproduction remains partial/blocked and is not mixed in.
- **Internal protocol/SAP:** four discovery universes from existing P0/P3 folds
  over 12 discovery participants (9 fit participants per universe); balanced
  N=3 via 12-block AG(2,3) BIBD and N=9 all9; full-support quantile placement;
  B=1440 primary, B=720 supporting; Arm A selected-alpha primary, Arm C-fixed
  `rho=0.01` control (df 14.4 at B1440/7.2 at B720); training-only common-
  reference NMSE; matched 3-fold participant-grouped inner selection; 768
  prespecified outer fits/1,152 Arm-A inner partitions; one-shot locked-test
  scoring only after freeze/fresh readiness/evaluation isolation; exact-test
  resolution/power/bootstrap limitations frozen in
  [P5A_STATISTICAL_ANALYSIS_PLAN.md](P5A_STATISTICAL_ANALYSIS_PLAN.md).
- **ds006040 conditional role feasibility:** four independence dimensions
  separated; committed ACM docs establish 16/28 exposed (8 active-task dev + 8
  prospective qual), 12 sealed; no committed active ACM protocol establishes
  continuing scientific need for the 12 sealed participants (current TIL-1H
  uses HAC; TIL-2 blocked; D-081 mandatory stop), but absence of need is not
  release and sealed policy remains. Deterministic ascending-ID/nonrandom prior
  selection implies potential selection bias/non-exchangeability; conditional
  design uses 10 training-core from 16 exposed (deterministic metadata-only
  selection; attrition tolerance≤6) and ≥10 untouched evaluation from 12 sealed
  (attrition tolerance≤2); evaluation isolation fail-closed; requires explicit
  ACM/researcher release, fresh P4-S0 Q0/Q1 technical qualification, matched
  19-channel discovery bridge before outcomes, and all previous gates.
- **P4-S0 verifier limitation:** `p4s0_verify.py` checks documentation
  consistency/links/hardcoded arithmetic/stop records, **not** independent
  provider-manifest truth or actual technical eligibility. Future ds006040 use
  requires independent source-level and empirical verification listed in
  [P5A_VERIFICATION_REPORT.md](P5A_VERIFICATION_REPORT.md) §4; no payload
  acquisition authorized/performed here.
- **Strategy comparison:** A highest fidelity/feasible now with low n and honest
  bounded inference; B potentially stronger external scope but blocked by
  authorization/exposure/technical/attrition/selection-bias and high resource/
  gate burden; C zero-cost transparent fallback with narrower publication
  scope. See [P5A_VALIDATION_STRATEGY.md](P5A_VALIDATION_STRATEGY.md).

## 3. Exact request for next stage P5-B (not granted by P5-A)

Authorize **only** a bounded one-shot P5-B internal locked-test confirmation:

- **Access:** 5 locked-test NeuroBOLT participants/8 locked-test scans from
  pinned release `dcec0d2c7fb2e8902b54f5b0245e847667937ea4` after fresh PASS
  readiness receipt; exact private 8-scan allowlist bound to P0 role manifest
  digest `dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120`;
  **no development-role data**, no external dataset, no ds006040/ds003768, no
  ACM MM private/sealed data, no public release of test IDs/predictions.
- **Execution:** freeze this protocol/SAP/code/config/seeds/source+checkpoint
  hashes before test access; extract frozen test features only (CPU band power;
  frozen GPU inference using existing verified checkpoints; 0 new checkpoints;
  0 training/fine-tuning); run the single prespecified primary condition plus
  prespecified C-fixed/B720 controls and independent postverify replay; no
  exploratory sweep, no post-test condition/tuning/exclusion/replacement, no
  test target in fitting/scaling/selection/reference.
- **Caps:** transfer ≤1,000,000,000 B (estimated 354,483,104 B for 24 locked-
  test source objects if not already local); peak private storage ≤5 GiB; CPU
  ≤8 CPU-core-hours; GPU ≤0.5 A6000 GPU-hour (one bounded job, zero training);
  no Slurm/GPU during P5-A; owner-only private root outside Git; fresh
  readiness/postverify receipts and synthetic negative/role-isolation tests.
- **Stop/report:** one-shot internal confirmation report with bounding wording
  (`INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED` only under all 5/5
  negative + `I<0`, `|I|≥0.01`, exact one-sided p=.03125; otherwise directional/
  underpowered or non-replication/invalid as predeclared); explicitly state
  same-cohort n=5, no external-cohort or population claim, no adequate-power
  claim, two-sided exact p≥.0625, bootstrap limitations. Stop after P5-B.

**Not authorized by P5-A:** any P5-B execution, locked/development access,
ds006040/ds003768 acquisition or sealed-role release, feature/target extraction,
role assignment, fitting, outcome scoring, GPU/Slurm job, new checkpoints,
external validation, ACM MM/main/shared-environment/existing-private-run
modification, or post-test protocol changes. P5-A stops here; await the separate
explicit authorization above.
