# P4-B0 — Statistical Analysis Amendment (Version 1)

Status: additive amendment to `P4_STATISTICAL_ANALYSIS_PLAN.md`; original P4-A
document preserved unchanged. No external outcomes accessed.

## 1. Power interpretation correction

The P4-A power table (median P3 participant interaction SD 0.03752; n=12
MDD80 0.0303; n=10 MDD80 0.0332; nominal power at 0.01/0.02/0.03/0.04/0.05 =
0.15/0.46/0.79/0.96/1.00 and 0.14/0.39/0.72/0.92/0.99) is **nominal
nonzero-effect detection power** under a two-sided alpha=0.05 normal/t
approximation for a single paired mean contrast. It is **not** the probability
of passing the joint confirmation gate, which additionally requires negative
sign, |I’|≥0.01, ≥75% negative evaluation participants and conditional
bootstrap CI upper<0. No joint-gate power is claimed. The threshold 0.01 is
not lowered; the study may be underpowered for small effects, and CI
including zero must not be equated with absence of effect.

## 2. Uncertainty interpretation correction

- **Conditional evaluation bootstrap** (10,000 resamples of untouched
  evaluation participants; fits fixed) quantifies evaluation-participant
  sampling variability conditional on the trained ensembles. It does not
  capture population-level training uncertainty, refitting variability across
  new training participants, or cohort/site shift.
- **Training universes:** the 10 leave-one-core-out 9-participant universes
  overlap heavily (share 9/10 core participants). Per-universe `I_u`,
  leave-one-core-out range and leave-one-universe-out range are descriptive
  sensitivity; a hierarchical resample over evaluation participants and these
  overlapping universes is **descriptive only**, not a valid population-level
  confidence interval and not multiplicity-adjusted inference.
- Draws (12 BIBD blocks), temporal windows, 64 ROIs and four families are
  repeated correlated measurements; they are averaged/described, never used
  as independent subjects for power/CI.

## 3. Failure/interpretation language

Pre-registered categories remain: confirmed external transport; directional
but not confirmed; inconclusive interaction with absolute allocation benefit;
non-replication/failure. Distinguish explicitly:
- **directional but imprecise/underpowered**: criteria 1–3 pass, CI includes
  0 → no confirmatory transport claim, no inference of no effect;
- **absent practical effect**: point estimate below |0.01| with tight CI or
  wrong sign/contradictory pattern consistent with absent practical effect;
- **contradictory**: opposite-sign/different ranking; report honestly.
Do not attribute external differences exclusively to cohort: preprocessing,
feature/target definitions, support windows, budget scaling, training roles
and evaluation design differ; report all documented deviations.

## 4. B360 bridge interpretation

The bridge is a same-cohort budget-transport control at B=360 using the exact
P0/P3 feature/target contract, centered 120-frame support and the same outer
folds/BIBD/inner-selection/DF conventions. It preserves the external primary
budget, endpoint and criterion regardless of bridge result. No adaptive change
to NATVIEW protocol is allowed after seeing bridge or external outcomes.
