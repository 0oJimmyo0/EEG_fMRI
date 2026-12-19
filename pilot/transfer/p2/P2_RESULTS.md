# P2 Results — Selection-Controlled Robustness of Paired-Supervision Allocation

Frozen protocol: `P2_FROZEN_PROTOCOL.md` / `P2_CONFIG.json`. All numbers below
come from the committed public artifacts `P2_RESULTS.json`, `P2_AUDIT.json`,
`P2_POSTVERIFY.json` and `P2_READINESS_RECEIPT.json`. Participant values are
anonymized/sorted lists only; raw predictions and participant/scan identifiers
stay in the private run directory `.work/runs/p2-allocation-robustness/`.

## 1. P2-A — Independent audit of P1 (`P2_AUDIT.json`, verdict PASS)

All 288 P1 configurations were audited without modifying any P1 file.

- **Archive/allocation integrity:** 288/288 archives present and SHA-256
  matched; every allocation replayed from frozen metadata was identical
  (0 mismatch).
- **Independent final refit:** independent numpy SVD Ridge at every stored
  selected alpha matched archived float32 predictions to max abs
  `2.37e-7` / max rel `5.92e-8` (frozen tolerances `1e-5`); independently
  recomputed metrics matched stored metrics to `8.88e-16` (tolerance `1e-6`).
- **Primary interactions reproduced:** B=1440 `I=-0.024388` (difference
  `2.8e-16`), B=720 `I=-0.035036` (difference `9.0e-17`). Raw-MSE interaction
  `I_mse=-0.024994` (B1440) and `-0.035877` (B720); 10/12 participants
  negative at each budget.
- **Coverage semantics audited:** P1 `unique_eeg_frames` equals the
  target-frame budget B for every config (number of fitted BOLD target
  frames, not raw EEG samples). Following the official 200-Hz, 16-s window
  `tmin=-16, tmax=0, crop=3200` contract, `L` contiguous targets nominally
  cover `3200+(L-1)*420` samples = `16+(L-1)*2.1` s per participant. Two of
  the 15 scans contain one 419-sample trigger step (1-sample / 5-ms deviation);
  actual trigger-endpoint coverage is therefore marginally below nominal
  (e.g. B1440, N=3: nominal 3065.7 s vs actual 3065.695–3065.7 s). Target-frame
  budget, nominal waveform coverage, actual waveform coverage, preprocessing
  support (501 frames) and BOLD acquisition duration are distinct and
  reported separately.
- **Selected-alpha diagnostics (P1):** 288 configs selected `alpha=10` (173),
  `100` (97) or `1000` (18, all at the upper grid boundary); zero lower
  boundary selections. Mean best-to-second-best inner-curve gap `0.0184`;
  mean curve range `6.52` (normalized MSE is an uncentered relative error, so
  alpha=10^7-10^9 blow up the curve range); mean inner-fold best-alpha agreement
  with the selected alpha `50.2%`.
- **Source identity:** the original P1 matrix log and the later idempotent
  resume were separated. All five fitting/prediction source files were last
  modified before the matrix log; only `aggregate.py` and `verify_gates.py`
  changed afterwards, and neither fits or archives predictions. The execution
  receipt was rewritten by the idempotent resume and matches the regenerated
  P1 readiness receipt; the original matrix log is retained as evidence.

## 2. P2-B — Matched three-fold inner selection on frozen P1 allocations

288 configs (4 folds × 3 draws × 2 budgets × N=3,6,9 × 4 families). Each
inner split trains on exactly `2B/3` frames and validates on exactly `B/3`
frames.

| Budget | Interaction I | |I| | Directionally negative | Screen |
|---|---|---|---|---|
| 1440 (primary) | -0.03449 | 0.03449 | 10/12 | **PASS** |
| 720 (supporting) | -0.03192 | 0.03192 | 10/12 | **PASS** |

Condition primary-common NMSE (participant-macro):

| Budget | Condition | P1 LOPO | P2-B 3-fold |
|---|---|---|---|
| 1440 | BP N=3 | 0.97193 | 0.97193 |
| 1440 | BP N=9 | 0.91667 | 0.91957 |
| 1440 | pretrained CBraMod N=3 | 0.97227 | 0.97227 |
| 1440 | pretrained CBraMod N=9 | 0.94140 | 0.95441 |
| 720 | BP N=3 | 0.98712 | 0.98712 |
| 720 | BP N=9 | 0.92682 | 0.93551 |
| 720 | pretrained CBraMod N=3 | 0.98839 | 0.98839 |
| 720 | pretrained CBraMod N=9 | 0.96312 | 0.96869 |

P2-B minus P1 LOPO interaction: B1440 `-0.01011` (more negative), B720
`+0.00312`. The change is driven almost entirely by pretrained-CBraMod N=9
NMSE increasing under three-fold selection (0.9414→0.9544 at B1440).

Variability (descriptive only): all 3 draws negative at both budgets (B1440:
-0.0341, -0.0367, -0.0328; B720: -0.0022, -0.0673, -0.0262); all 4 outer
folds negative (B1440: -0.0206, -0.0440, -0.0593, -0.0141; B720: -0.0292,
-0.0371, -0.0312, -0.0302); leave-one-participant-out interaction range
0.0120 (B1440) and 0.0153 (B720), always negative.

Other endpoints (B1440, P2-B): raw-MSE interaction `-0.03532` (10/12
negative); BP N=9 vs N=3 mean Pearson r 0.3008 vs 0.2877, pred variance
0.0587 vs 0.0142; pretrained CBraMod 0.2686 vs 0.2452, variance 0.0412 vs
0.0337.

Secondary controls (interactions vs BP): BP vs pretrained LaBraM `-0.02590`
(B1440, 8/12) / `-0.03847` (B720, 8/12); pretrained CBraMod vs random
CBraMod `+0.00276` (B1440, 4/12 neg) / `+0.01580` (B720, 6/12);
pretrained CBraMod vs LaBraM `+0.00859` / `-0.00655`.

### Prespecified fixed-alpha sensitivity (`p2b_fixed_alpha`, 288 configs)

| Budget | alpha | BP9 | PT9 | BP3 | PT3 | I | neg |
|---|---|---|---|---|---|---|---|
| 1440 | 1 | 0.9744 | 1.0215 | 1.1167 | 1.1803 | +0.01652 | 5/12 |
| 1440 | 10 | 0.9167 | 0.9414 | 0.9644 | 0.9814 | -0.00767 | 6/12 |
| 1440 | 100 | 0.9623 | 0.9673 | 0.9615 | 0.9685 | +0.00199 | 6/12 |
| 720 | 1 | 1.0338 | 1.1200 | 1.1996 | 1.3332 | +0.04742 | 5/12 |
| 720 | 10 | 0.9268 | 0.9640 | 0.9957 | 1.0118 | -0.02104 | 9/12 |
| 720 | 100 | 0.9657 | 0.9713 | 0.9646 | 0.9719 | +0.00175 | 4/12 |

At the primary budget no fixed common alpha reproduces a negative
`|I| >= 0.01` interaction (`alpha=10` gives `-0.00767`, 6/12 negative). At the
supporting budget only `alpha=10` yields a negative screened interaction
(`-0.02104`, 9/12). The selected-alpha effect therefore is not simply a common
fixed alpha; it includes per-config alpha heterogeneity across families and N.

## 3. P2-C — Balanced full-support allocation sampling with matched selection

864 configs (4 folds × 9 balanced draws × 2 budgets × N=3,6,9 × 4 families),
same outer folds, features, targets, budgets and three-fold inner selection.

| Budget | Interaction I | |I| | Directionally negative | Screen |
|---|---|---|---|---|
| 1440 (primary) | -0.01749 | 0.01749 | 8/12 | **FAIL** (consistency) |
| 720 (supporting) | -0.02320 | 0.02320 | 11/12 | **PASS** |

- Primary-budget direction and magnitude criterion are met (`I<0`,
  `|I|>=0.01`), but participant consistency is 8/12, one short of the frozen
  9/12 requirement. No threshold was lowered.
- All 4 outer folds had negative interaction at both budgets (B1440: -0.0097,
  -0.0093, -0.0224, -0.0285; B720: -0.0091, -0.0069, -0.0089, -0.0679).
- Draw-to-draw variability is larger than in P2-B: B1440 draw interactions
  `+0.0002, -0.0102, -0.0524, +0.0203, -0.0118, -0.0396, -0.0112, -0.0094,
  -0.0433`; B720 `-0.0211, +0.0007, -0.0700, -0.0225, -0.0047, -0.0450,
  +0.0023, -0.0142, -0.0342`.
- Participant-level B1440 values range -0.0804 to +0.0153 (8 negative,
  4 positive); leave-one-participant-out range 0.0087 (always negative).
  B720 participant values -0.0945 to +0.0055 (11 negative).
- Raw-MSE interaction B1440 `-0.01794` (8/12 negative), B720 `-0.02371`
  (11/12). B1440 BP N=9 vs N=3 r 0.3030 vs 0.2832, pred variance 0.0283 vs
  0.0172; pretrained CBraMod r 0.2672 vs 0.2436, variance 0.0317 vs 0.0276.
- Condition primary-common NMSE at B1440: BP N=9 0.9456, PT N=9 0.9586, BP
  N=3 0.9794, PT N=3 0.9749 (P2-B was 0.9196 / 0.9544 / 0.9719 / 0.9723).
- Secondary controls (P2-C): BP vs LaBraM `-0.01875` (B1440, 8/12) /
  `-0.02585` (B720, 10/12); pretrained vs random CBraMod `+0.00651` (6/12
  neg) / `+0.01019` (5/12); pretrained CBraMod vs LaBraM `-0.00126` /
  `-0.00266`.

### Selected-alpha behavior in P2

- P2-B: alpha 10 (128), 100 (142), 1000 (18 upper-boundary of 288); mean
  best–second gap 0.0154; inner-fold best-alpha agreement with selected alpha
  61.1%.
- P2-C: alpha 10 (249), 100 (562), 1000 (53 upper-boundary of 864); mean gap
  0.0138; agreement 58.4%.
- By group (P2-C, B1440): at N=3 BP selected alpha=10 in 3/36 vs at N=9 in
  16/36; pretrained CBraMod 11/36 at N=3 vs 17/36 at N=9; alpha=1000
  (boundary) appears mainly at N=3 (BP 3/36, PT 3/36).

## Summary of the three prespecified questions

1. **Audit (P2-A):** PASS. P1 primary metrics and interactions reproduce to
   floating precision; coverage accounting clarified; P1 fitting source
   identity separated from the regenerated receipt.
2. **Selection control (P2-B):** PASS at both budgets; the negative
   interaction is not an artifact of leave-one-participant-out inner
   selection and is slightly larger under matched three-fold selection.
3. **New balanced sampling (P2-C):** directionally negative at both budgets
   and all folds, screen PASS at B=720, but screen FAIL at primary B=1440 on
   participant consistency (8/12 vs required 9/12), with substantial
   draw-to-draw variability and smaller magnitude than P1/P2-B.
