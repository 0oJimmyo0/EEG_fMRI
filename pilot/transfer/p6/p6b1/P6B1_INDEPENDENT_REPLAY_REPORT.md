# P6-B1 — Independent Complete-Matrix Replay Verification Report

Status: **PASS — decision `INDEPENDENT_REPLAY_PASS`; 19 check categories passed / 0 failures; stop scientific interpretation only after this replay PASS.** Created `2026-12-20T18:02:40Z`.

## Independent implementation scope

`p6b1_full_replay_v2.py` (versioned preflight hash-key repair of the original bound `p6b1_full_replay.py`, which remains preserved byte-identically) reconstructed the complete matrix without importing production fitting, production matrix driver or production scoring as an oracle: own target loader (checksum before decode, ROI/frame validation, finite support), own feature cache loader/hash validation, own StandardScaler/PCA/SVD-Ridge parameters, own fixed-df 300-step bisection, own inner selection curves/Arm H/Arm C predictions, own per-scan and per-participant metrics including decomposition, own condition/contrast aggregation, exact sign-flip/Holm diagnostic arithmetic and amended A1 classification. Production artifacts/predictions/scoring results were used only as the compared target, not as fitting/scoring oracle.

## Replay coverage and worst-case differences

- Shards verified: 84 (21 tasks × 4 outer universes); records compared: 20736 / 20,736; condition groups: 432; contrasts: 207; 12 participants × 12 draws; selected allocation/partition/held-scan/fit-scan identity checks passed; no extra or missing records.
- Frozen tolerances and observed maxima:

| Verification quantity | Frozen tolerance | Observed worst case |
|---|---|---|
| Scaler mean / scale max abs | 1.0e-10 / 1.0e-10 | 0 / 0 |
| Coefficient max abs | 1.0e-06 | 0 |
| Intercept max abs | 1.0e-08 | 0 |
| Prediction max abs / rel | 1.0e-05 / 1.0e-05 | 0 / 0 |
| Singular values max abs | ≤ coefficient tolerance 1e-6 | 0 |
| Selection curve max abs | 1.0e-06 | 0 |
| Achieved df max abs | 1.0e-08 | 0 |
| Arm C target df relative error max | 1.0e-06 | 6.168e-16 |
| Arm C alpha normalized relative max | 1.0e-07 | 0 |
| Arm C achieved df max abs | 1.0e-08 | 0 |
| PCA explained variance ratio max abs | 1.0e-10 | 0 |
| PCA components max abs | ≤ coefficient tolerance 1e-6 | 0 |
| PCA mean max abs | 1.0e-10 | 0 |
| PCA prediction max abs | 1.0e-05 | 0 |

- Metric array max abs diff vs production scoring: 0 (tolerance 1.0e-08 abs + 1.0e-08 rel); per-ROI metric array max abs diff: 0; all 62,208 participant-draw entries and 207 contrast aggregations passed within frozen tolerances.
- Independent sign-flip/Holm diagnostics matched within 1.0e-12; paired-t/bootstrap values in private detailed replay receipt; classifications matched exactly for all five representations.
- Common-reference denominators: independently rebuilt per outer fold from all 501-frame support targets of all scans of the nine outer-fit participants, verified finite/positive, hash-matched to private evaluator-only denominators; fitting code exposes no reference-variance argument and reference variance is not persisted in fit artifacts.

## Technical invalidations/failures

- Failure categories: {'alpha_diagnostics': 0, 'classifications': 0, 'common_reference': 0, 'conditions': 0, 'contrasts': 0, 'diagnostics': 0, 'worker': 0}.
- Result: `INDEPENDENT_REPLAY_PASS`; no technical invalidation; full scientific interpretation is permitted only with this PASS and full cache/pilot/production receipts preserved.

Public replay receipt SHA-256 `a491abf68db3ad080bc3db91f1c9f8c31a9fe4efeffaa8b2a4ab36ae052853ec`; private detailed evidence remains outside Git. **STOP after full P6-B1; P6-C/P6-D/P7 NOT AUTHORIZED.**

