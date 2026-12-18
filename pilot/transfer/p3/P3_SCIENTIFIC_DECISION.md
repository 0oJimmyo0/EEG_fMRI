# P3 Scientific Decision

## Decision

**Supported claim: representation-dependent allocation robust to sampling
policy and readout complexity** (within this same-cohort CPU Ridge
decomposition).

P3 was an explanatory decomposition, not a screen-recovery optimization. Across
all **32 prespecified cells** (2 budgets × 2 temporal placements × 2 allocation
policies × 4 readout arms), the P1/P2 interaction
`I = [NMSE_BP(9) − NMSE_PT(9)] − [NMSE_BP(3) − NMSE_PT(3)]` was **negative**
(range −0.07283 to −0.02664), with 9–12/12 negative participants per cell and
negative per-fold interactions in all 128 cell-folds. The historical practical
screen (negative `I`, `|I| ≥ 0.01`, ≥9/12 negative participants) is satisfied
descriptively in 32/32 cells, but **no cell is promoted** as a replacement
primary result.

## What the decomposition shows

1. **Participant-allocation policy is not the explanation.** P2-C's repeated
   triples were replaced by 12 distinct seeded random triples and the
   pair-balanced 12-block affine-plane BIBD (each of 9 outer-fit participants
   4×, every unordered pair 1×). At primary B=1440, `I_bibd − I_random` is
   −0.00010 to +0.00376 (≤0.0038 across arms), far too small to remove the
   effect. At B=720 it is ≤0.0135 and never reverses sign. The P2-C failure of
   the descriptive screen at B1440 (8/12 negative) is therefore tied to its
   repeated-triple sampling design (only 3 unique triples/fold; 27/36 pairs
   never co-occurring), while the underlying effect is reproduced under
   diverse balanced sampling. P2-C artifacts remain preserved as verified
   design-limited results.
2. **Temporal placement modulates magnitude but not direction.** At B=1440,
   placement changes `I` by −0.01150 (selected alpha/selected complexity) to
   +0.00324 (fixed alpha/fixed complexity) depending on arm; all remain
   negative. At B=720 placement differences range −0.00766 to +0.01691, again
   without sign reversal. Because at B=1440 N=3 (L=480) anchor and full-support
   windows coincide and N=9 (L=160) includes all participants under both
   policies, placement and allocation policy act on disjoint terms at the
   primary budget and their interaction on `I` is exactly zero by design.
3. **Readout regularization changes magnitude, not sign.** Effective-DF-matched
   Ridge (training-only inversion `df = Σ s_i²/(s_i² + alpha_norm·n_fit)`,
   targets fixed before scoring) still produces negative interactions at every
   cell: selected complexity B1440 −0.04388 to −0.05144, fixed complexity
   rho=0.01 −0.06180 to −0.06751; B720 −0.03805 to −0.04389 and −0.02664 to
   −0.03346 respectively. Selected-vs-fixed-alpha differences range −0.00400
   to +0.01299 at B1440 and +0.00947 to +0.02562 at B720. Alpha selection
   affects the magnitude (and P2-C selected alpha=1000 upper-boundary readouts
   are near-mean effective df ≈0.65, not an interior optimum), but matching
   effective complexity or fixing alpha does not eliminate the
   representation-dependent allocation effect. Thus the effect is **not
   substantially explained by the normalized-alpha/effective-DF mismatch**.
4. **Absolute N=9 benefit exists for both representations.** Per-participant
   `NMSE(N=3) − NMSE(N=9)` at B1440 is positive in every cell for both
   representations: band power mean +0.07266 (range +0.06565 to +0.08718),
   pretrained CBraMod mean +0.01854 (range +0.00487 to +0.03048). At B720 both
   are on average positive (+0.05951 BP, +0.01227 PT), with four C-fixed PT
   cells marginally negative (−0.003 to −0.0004). The negative interaction is
   therefore a **relative** difference in returns to participant coverage
   (more participant coverage helps band-power Ridge substantially more than
   pretrained pooled CBraMod Ridge), not a failure of pretrained features to
   benefit at all.
5. **Overall interpretation.** The primary supported claim is the first
   prespecified outcome: the representation-dependent allocation effect is
   robust to participant sampling policy and to effective readout complexity
   in the training-role, four-outer-fold Ridge setting. This is not causal
   proof: temporal location, participant composition, and readout complexity
   are controlled/randomized by design but remain observational decompositions
   on one shared 12-participant/15-scan cohort (3 outer-held participants per
   fold, 4 folds with shared training participants), with overlapping draws and
   segments and only two feature families. The magnitude is sensitive to
   temporal placement and readout setting, so “robust” refers to sign and
   persistence across the frozen decomposition, not invariance of effect size.

## Proposed manuscript framing

- **Proposed title:** *Participant coverage benefits band-power Ridge more than
  pretrained pooled CBraMod features for EEG-to-fMRI encoding: a sampling and
  readout-complexity decomposition.*
- **Central claim:** At a fixed target-frame budget, allocating training data
  to more participants (N=9 vs N=3) reduces ROI-macro normalized MSE more for
  band-power Ridge than for pretrained pooled CBraMod Ridge; the negative
  representation-by-allocation interaction persists across distinct balanced
  participant sampling designs, temporal placement policies, matched
  three-fold alpha selection, and training-only effective-degrees-of-freedom
  matching, while absolute N=9 benefit remains positive for both
  representations at the primary budget.
- **Remaining evidence requirements before a confirmatory publication claim:**
  1. Independent cohort/site confirmation with participant-level separation
     from the current discovery cohort, generated once under the official
     NeuroBOLT preprocessing/cache contract without outcome-based feature or
     sample selection.
  2. Pre-registration of the single primary interaction, primary budget B=1440,
     the two representations, pair-balanced allocation design, effective-DF
     control, and participant-level uncertainty model; no exploratory
     same-cohort sweeps after P3.
  3. Participant-level uncertainty accounting for nested folds (hierarchical
     bootstrap or mixed model over held-out participants/scans rather than
     treating draws as independent), and confirmation that the confidence
     interval for `I` excludes zero.
  4. Evidence across additional encoders/feature sets and/or acquisition sites
     to establish whether the representation difference generalizes beyond
     band power vs pretrained pooled CBraMod; report absolute metrics and
     negative result cases alongside the interaction.
  5. Mechanistic checks that distinguish participant-composition coverage from
     temporal-frame coverage (e.g., fixed per-participant frames and fixed
     participant set with varying frame budgets) without optional stopping.

## Smallest defensible independent validation design

- One **new independent cohort** (no participants/scans overlapping the current
  12 participants/15 scans) with at least **12 participants** to preserve the
  frozen geometry: 4 participant-grouped outer folds, 9 outer-fit / 3
  outer-held participants (15 scans if the acquisition matches the current
  protocol; at least one scan per participant, consistent official loader).
- CPU-only verification of existing caches; pre-register **one primary test**:
  B=1440, N∈{3,9}, band power vs pretrained pooled CBraMod, full-support
  common-quantile placement with 12 distinct seeded random triples and the
  12-block AG(2,3) BIBD, matched 3-fold participant-grouped alpha selection
  (arm A) with fixed-complexity rho=0.01 (arm C-fixed) as the readout-complexity
  control; identical 501-frame evaluation support; `I` and absolute
  `NMSE(3)−NMSE(9)` as co-primary/descriptive endpoints with the historical
  screen only descriptive.
- Use the frozen P3 pipeline unchanged (except metadata seeds/cohort paths),
  fresh readiness + independent post-verify receipts, and a participant-level
  bootstrap/mixed uncertainty interval. If resources permit, ≥24 participants
  improves fold precision but is not required for the minimal confirmatory
  design above.

## Explicit limitations and stop rule

- Same-cohort discovery result; 12 participants, 15 training scans, 4
  overlapping outer folds; draws, segments and allocation policies are not
  independent subjects. No development/locked-test data were read; no new
  neural training, encoder extraction or dataset downloads occurred.
- No claim of causal mechanism from sensitivity alone; no promotion of a P3
  favorable arm into a replacement primary result; no further same-cohort
  exploratory sweeps without separate justification.
- **Stop after P3** commit/push and remote/PR verification. Do not begin
  independent-cohort acquisition or new model development automatically.
