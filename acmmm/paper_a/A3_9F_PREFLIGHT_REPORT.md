# A3-9F Preflight and Frozen Protocol Report
**Date:** 2026-12-28  
**Starting HEAD:** `7e9a8d31595041dccfe375c65beafa0bc764a3d5`  
**Status:** `A3_9F_PROTOCOL_FROZEN_VERIFIED`  
**Protocol SHA-256:** `8da8d4e17b4a6bd472c3423fcfdf1f08fc6fdffc298941f75201b0ea3f41af30`  
**Receipt:** `receipts/A3_9F_FREEZE_RECEIPT.json`
- Reused exact A3-9D inventory (1,700 blocks, 27,200 rows/support), A3-9E standardization, shape-equal weights, fixed selection/calibration/evaluation roles; all preserved hashes recorded; no training artifacts existed before freeze.
- Budgets k=[0, 1, 2, 5, 10, 20, 50, 100, 170], directions up/down (q=k/1700, 1-k/1700), targets C/T, seeds [42, 1027, 3407, 67, 666]. Existing seed-specific k=170 supports/assignments preserved exactly; endpoint support parity exact: `True`; q0/q1 base identical across seeds: `True`; 30 seed×direction×assignment orderings unique: `True`.
- Support construction: 270 support specs (220 unique hashes); unweighted q exact (max gap `0.00e+00`); weighted-q conflicts `240/270`, max gap `9.71e-05`; shape coverage `[0, 10]`, color coverage `[0, 10]`, texture coverage `[0, 10]`; max TV shape/color/texture `0.903/0.802/0.806`.
- Verified exact Boolean identifying-block recovery: `True`; unchanged additive bounds/inventory/slot balance: `True` / `True`; nuisance exact cues `True`, lookup material flags total `0` (LOBO bal-acc max abs dev `0.0295`, NLL gain max `2.30e-05`).
- Training/metrics/inference frozen before outcomes: FUSE2 only fixed epoch20 (no selection/calibration/tuning), 420 new runs at intermediate k + 40 reused A3-9E ordinary endpoint runs; primary H1/H2/H3 with shape-level t df9, Holm-3, exact sign-flip, LOSO, seed/assignment ranges; threshold-crossing and represented/unrepresented-shape analyses descriptive only. CPU ≤12 core-hours; GPU unavailable/0; cached features only; no downloads/installs/backbone training/sealed access/literature/publication verdict/redesign/ICME/Paper B. **STOP after A3-9F.**
