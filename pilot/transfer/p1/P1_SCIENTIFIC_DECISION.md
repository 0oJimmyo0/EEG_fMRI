# P1 Scientific Decision

**Decision date:** 2026-12-17. **Scope:** bounded publication-oriented
paired-supervision allocation pilot, training-role data only.

## Decision

**P1 PILOT PRACTICAL SCREEN: PASS at the primary budget B=1440 (and PASS at
supporting B=720), with a negative interaction.** Under the frozen protocol,
the participant-diversity allocation interaction between band-power Ridge and
frozen pooled pretrained-CBraMod Ridge is:

- **B=1440 (primary):** `I = -0.024388`, `|I| >= 0.01`, directionally
  consistent in **10/12** participants (negative; 2 positive), all 3 draws
  negative.
- **B=720 (supporting):** `I = -0.035036`, `|I| >= 0.01`, **10/12**
  participants negative (2 positive), though one of 3 draws is positive
  (`+0.010998`).

The negative interaction means that shifting a fixed total supervision budget
from fewer participants with longer recordings (N=3) to more participants with
shorter recordings (N=9) reduced held-out NMSE more for band-power Ridge than
for frozen pooled pretrained-CBraMod Ridge. This is a pilot directional
finding, not a statistical significance result, universal scaling law,
observability-ceiling estimate, or publication-readiness certification.

## Supporting observations

- **More participant diversity generally helped:** N=9 vs N=3 absolute NMSE
  deltas were negative for all four families at both budgets, largest for
  band power (-0.0553 at B=1440; -0.0603 at B=720) and smallest/most
  participant-inconsistent for random CBraMod at B=720 (-0.0025, 9/12 lower).
- **More total budget helped:** B=1440 vs B=720 was negative for all 12
  family/N combinations (-0.0087 to -0.0242), with participant consistency
  7/12–10/12.
- **Pretrained vs random CBraMod interaction:** positive direction
  (+0.0069 at B=1440, +0.0227 at B=720), meaning the pretrained advantage over
  random initialized features was larger under more participants, but
  consistency was only 6/12 and 7/12 and neither met the prespecified
  practical screen. Only one pooled random seed was verified/available.
- **LaBraM sensitivity:** negative interaction vs band power
  (-0.0216 at B=1440, -0.0422 at B=720) but only 8/12 directionally
  consistent at each budget; its absolute N=9 effect was negative at both
  budgets (-0.0336, -0.0181).
- **Verification:** all 288 configurations completed; independent replay
  passed for allocation, archive hashes, selected alpha and metrics
  (`P1_REPLAY_REPORT.json`); readiness receipt is fresh and enforced.

## What this does and does not authorize

- **Supports:** reporting a bounded, prespecified pilot signal that
  supervision allocation across participant diversity vs recording duration
  interacts with EEG representation/readout family on paired EEG–fMRI
  prediction risk, specifically that band-power Ridge benefits more from
  participant diversity than frozen pooled pretrained CBraMod Ridge under
  this data contract.
- **Does not support:** claims of universal scaling laws, observability
  ceilings, clinical utility, significance testing, generalization beyond
  the 12 training participants/15 scans, or changing the frozen protocol's
  test set threshold. No development or locked-test data were accessed.
- **Next authorization:** do not launch D2–D4, new feature extraction, new
  cohorts, or locked evaluation from this result. Researcher review is
  required before any follow-up authorization; P1 itself is complete as a
  bounded pilot.
