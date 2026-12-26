# P2 Scientific Decision

**Decision date:** 2026-12-17. **Scope:** bounded historical training-role
robustness analysis of P1's paired-supervision allocation interaction; no new
data, encoders, features, locked evaluation or significance claims.

## Decision

**P2 verdict: SELECTION-ROBUST BUT SAMPLING-SENSITIVE; primary-budget
robustness screen NOT fully met.** P1's negative allocation interaction is not
an artifact of leave-one-participant-out inner selection, but it is attenuated
under balanced full-support sampling and is not reproduced by a common fixed
normalized alpha at the primary budget.

- **P2-A (audit of P1): PASS.** All 288 P1 configurations independently
  refit (max abs prediction diff `2.37e-7`), metrics reproduced to `8.9e-16`,
  primary interactions reproduced to floating precision, coverage accounting
  clarified, and execution-time fitting-source identity separated from the
  regenerated receipt. P1 primary results stand.
- **P2-B (matched three-fold selection, frozen P1 allocations): PASS at both
  budgets.** B=1440 `I=-0.03449`, 10/12 participants negative, all 4 folds and
  all 3 draws negative; B=720 `I=-0.03192`, 10/12 negative. The selection
  control does not weaken P1.
- **P2-C (9 balanced full-support draws, matched selection):** B=720
  `I=-0.02320`, 11/12 negative (PASS). Primary B=1440 `I=-0.01749`, negative
  with `|I| > 0.01`, all 4 folds negative, but only **8/12** participants
  directionally consistent, one short of the frozen 9/12 screen (FAIL on that
  criterion). Draw interactions ranged from `+0.0203` to `-0.0524`.
- **Fixed-alpha sensitivity:** at B=1440 no fixed common alpha (1, 10, 100)
  yields a negative screened interaction (`alpha=10`: `-0.00767`, 6/12); at
  B=720 `alpha=10` yields `-0.02104`, 9/12. The selected-alpha interaction at
  the primary budget is therefore not a single-alpha effect; it involves
  per-config alpha selection/heterogeneity across families and N.

## Narrowing of the P1 finding

1. The direction — participant-diverse allocation (N=9 vs N=3 at fixed frame
   budget B) benefits **band-power Ridge more than frozen pooled pretrained
   feature models** — holds across selection regimes and across all outer
   folds at both budgets.
2. The **magnitude and participant consistency at the primary budget
   (B=1440)** depend on the sampling/spatial-placement regime and on
   per-config normalized-alpha selection. P1's specific primary-budget
   practical screen is therefore not robust to a new balanced full-support
   draw; the P1 report should be read as a bounded, sampling-sensitive pilot
   signal, not a stable effect size.
3. The secondary contrast **band power vs pretrained LaBraM** is negative at
   both budgets in both selection-control and new-sampling arms (8/12–10/12
   consistent), while **pretrained vs random CBraMod** and **pretrained
   CBraMod vs LaBraM** interactions are near zero and inconsistent. This
   supports a narrower reading: handcrafted spectral (band-power) features
   gain more from participant diversity than pretrained feature families,
   rather than a pretrained-CBraMod-specific property.

## Recommended smallest publication-oriented next experiment (P3)

A single **2×2 factor-decomposition mechanism check** on the existing frozen
12-participant training caches (no new data/features/encoders):

- **Factor A — temporal placement:** P1 centered 480-frame anchor segments vs
  P2-C full-support start-quantile segments.
- **Factor B — participant-draw allocation:** P1 3-draw permutations vs
  P2-C balanced nested 9-draw allocation.
- **Model contrast:** band power vs pretrained CBraMod Ridge (primary), with
  pretrained LaBraM and random CBraMod as controls.
- **Design:** N=3 and N=9, B=720 and B=1440, both matched three-fold selection
  and fixed `alpha=10` as prespecified arms, to identify whether the
  primary-budget attenuation is driven by temporal placement (segment position
  heterogeneity across the support) or by participant combination/balance, and
  whether per-config alpha selection mediates it. Scope roughly 4 folds × 3
  draws × 2 budgets × 2 N × 2 families × 2 placements (192 configs) plus
  fixed-alpha arms.

No confirmed robust interaction at the primary criterion should be promoted to
a paper claim until this decomposition is run and passes a fresh prespecified
screen. No threshold was lowered and no post-hoc optimization was performed.

## Limits

- Descriptive uncertainty only: outer folds share 12 discovery participants
  and draws/windows are not independent subjects.
- All NMSE values remain near the train-mean baseline (~0.92–1.01); no
  significance, universality or observability-ceiling claim.
- P2 remains training-role-only; no development or locked-test access, no new
  feature extraction, no model expansion. D2–D4 remain unauthorized.
