# ICME-R12H / ICME-R12H-R Final Report — Readout-Dependent Allocation Conclusions Under Useful Prediction

**Stage:** ICME-R12H-R (additive indexing-defect repair and completion of the frozen ICME-R12H investigation). **Starting verified HEAD:** `67df88057db83ab56236402409a565d902c0b23f` on `codex/t0-transfer` (PR #3). **Final decision:** `R12H_REVERSALS_PERSIST_UNDER_USEFUL_PREDICTION`; **frozen classification rule result:** `REVERSALS_PERSIST_UNDER_USEFUL_PREDICTION`.

**Authorization and scope:** synthetic continuous targets built only from frozen R10 ds007216 C1/C2/F1/F2 EEG feature caches and frozen R10 B360 participant roles/allocation manifests; no real fMRI targets loaded for simulation design or evaluation; no new participant data, downloads, GPU, NeuroBOLT, R13/R14, new teachers, mitigation search, datasets or manuscript drafting. All prior R12/R12F/R12G findings and frozen artifacts (including `SURROGATE_NULL_MISCALIBRATED`, failed NEC/i.i.d. proxy labels, `R12G_NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC`) are preserved unchanged.

**Freeze and repair provenance:** the original R12H protocol/config/core code/dependency hashes were frozen at commit `67df880` before execution. A confirmed indexing defect in frozen `r12h_sim.py::_run_task` (correlated participant-varying sensitivity rows copied shared primary source rows 1–9 instead of source rows 10–18) was independently reproduced with sentinel tensors and direct condition-specific evaluation. Independent audit `R12H_R_DEFECT_AUDIT.json` **PASS 15/15** mapped all 38 conditions and 116 grid-rep-condition rows (18 affected rep×condition rows), verified all existing task payloads/labels/counts/alpha domains, and quarantined original outputs. Repair execution v1 froze explicit source→destination row separation (`R12H_R_REPAIR_MANIFEST.json`); parity-verified exact-equivalent v2 (`R12H_R_REPAIR_V2_MANIFEST.json`, `R12H_R_V2_PARITY_TEST.json`) accelerated only metric aggregation (`r12h_engine_fast.py`) while reusing verified completed v1 tasks and preserving all original frozen files/outputs. No methodology, seeds, teachers, grids, thresholds or classification rules changed.

## 1. Task 1 — Teacher recoverability and known-risk references

`R12H_TASK1_TEACHER_AUDIT.json/.md` **PASS 98/98**. Synthetic teachers are global unit-RMS and temporally demeaned. Planted C1/F1 teachers lie exactly in their intended four-column latent spans (recoverability R² 1.000000) with low cross-representation projection (~0.02–0.10); `common_balanced` shared-mapping recovers ~0.25–0.26 variance from each single representation and 1.000000 from the four-representation union (participant-varying recovers 1.000000 with participant-specific spans). Population oracle references show positive oracle improvement over zero and training-mean predictors for every non-null SNR condition and zero improvement for null conditions. Teacher favoritism is explicit: planted teachers intentionally favor C1/F1; `common_balanced` is construction-balanced and is the non-favoritism teacher.

## 2. Task 2/3 — Readouts, usefulness, gains, interactions, reversals and regret

**Frozen grids:** primary C1/F1 × 10 primary conditions × D=500; sensitivity_rep C2/F2 × D=100; sensitivity_mechanism C1/F1 × 28 conditions × D=100; independent reference expected-risk grid C1/F1 × 10 primary conditions × D=200. All 1,440 task files completed with zero errors, exact counts/labels/universes, max engine decomposition closure 6.7e-16 (`R12H_INDEPENDENT_VERIFICATION_RECEIPT.json` **PASS 47/47**, independent direct-fit replay 10 cases max metric diff `5.75e-8`, alpha diff `4.84e-6`).

**Usefulness (test draws; both zero and training-mean improvement CIs >0, r>0, R²>0):** 21/100 primary condition×rep×arm cells useful; useful by arm: A 5, H 5, C_rho0.01 5, fixed_norm100 5, CV_1SE 1. Useful cells occur only at strong (18) and moderate (3) SNR; null and weak strata have none. Sixteen readout-pair condition×rep cells are jointly useful (both arms useful).

**Frozen readout contrast `D_{a,b}=NMSE_a−NMSE_b`:** primary A−C pooled test mean `−0.013643` (energy `+0.019614`, alignment `−0.033256`, max closure `2.21e-9`). Primary-test allocation gain G (N3−N9) and representation interaction I are:
- Arm A: mean G `+0.008924` (range −0.003373 to +0.083230), mean I `−0.003389` (range −0.063138 to +0.021588).
- Arm H: mean G `+0.008898`, mean I `−0.003398` (nearly identical to A, as expected by restricted grid).
- C_rho0.01: mean G `−0.002270`, mean I `−0.000502`.
- fixed_norm100: mean G `−0.002410`, mean I `+0.001167`.
- CV_1SE: mean G `+0.001551`, mean I `+0.005840`.

**Expected-risk vs finite-draw reversals:** on independent reference draws, 46/120 primary condition×rep×pair cells meet the frozen expected-risk reversal rule (`sign(G_a) != sign(G_b)` and paired bootstrap 95% CI of `G_a−G_b` excludes 0). Of these, 11 are in jointly useful cells and 35 in non-useful/weak cells. By pair, expected reversals (of 20 cells): A vs C 12, A vs fixed_norm100 10, A vs CV_1SE 8, C vs fixed_norm100 2, C vs CV_1SE 8, fixed_norm100 vs CV_1SE 6. Finite-draw sign reversal rates are much larger for contrasts involving A (mean 0.4898 for A vs C, 0.4695 A vs fixed, 0.3525 A vs CV), indicating many finite-draw near-zero sign flips alongside genuine expected-risk reversals. The 11 useful expected-risk reversals all occur at strong SNR (10) or moderate F1 F1_planted (1):
- C1 C1_planted strong: A vs C, A vs fixed_norm100 (2 cells).
- F1 common_balanced strong: A vs C (finite rate 0.996), A vs fixed_norm100 (0.930) (2 cells).
- F1 C1_planted strong: A vs C, A vs fixed_norm100 (2 cells).
- F1 F1_planted moderate: A vs fixed_norm100 (finite rate 0.916) (1 cell).
- F1 F1_planted strong: A vs C, A vs fixed_norm100, C vs CV_1SE, fixed_norm100 vs CV_1SE (4 cells).

**Decision/regret:** across all 120 primary reference cells, preferred allocation labels disagree between readout arms in 51 cells; mean cross-protocol expected regret a→b is `0.002021` (max `0.046899`) and b→a `0.004290` (max `0.083460`). Over the 46 expected reversal cells, mean regret a→b `0.005028` and b→a `0.010205`.

**Frozen classification rule result:** the rule requires ≥2 expected reversal cells in jointly useful cells and at least one common-balanced useful reversal with finite-draw sign reversal rate ≥0.10. Both hold (11 useful expected reversals; F1 common_balanced strong A vs C finite rate 0.996 and A vs fixed 0.930), so the frozen rule returns **`REVERSALS_PERSIST_UNDER_USEFUL_PREDICTION`**, with the explicit caveat that useful cells are restricted to strong/moderate SNR and only one common-balanced cell pair passes; 35 expected reversals are outside useful cells (weak/null/non-jointly-useful).

## 3. Additive R12H-R interpretation audit (separate from frozen classification)

The real-study estimand is reconstructed separately from the frozen readout contrast:

`D_interaction = (G_{F1,A} − G_{C1,A}) − (G_{F1,C_rho0.01} − G_{C1,C_rho0.01})`.

It is distinct from the frozen `D_{a,b}=NMSE_a−NMSE_b`, and all six prespecified classification pairs are unchanged. On primary test draws (D=500), mean `D_interaction = −0.002887` (energy `−0.005361`, alignment `+0.002474`); every one of the 10 condition-specific 95% CIs excludes zero, 8/10 condition means are positive, and only 1/10 conditions has all four contributing cells jointly useful (C1_planted strong). Independent reference draws give mean `−0.002922` (energy `−0.005316`, alignment `+0.002394`), 10/10 CIs excluding zero, 8/10 positive, 1/10 joint-useful. Per-condition paired MC intervals, bootstrap intervals, individual G intervals, energy/alignment decomposition and joint-usefulness flags are in `R12H_R_INTERACTION_AUDIT.csv/.json`. These intervals are conditional Monte Carlo uncertainty given frozen feature geometry, manifests and evaluation participants with independent synthetic targets; they do not quantify participant generalization or real fMRI signal validity.

## 4. Verification, resources and STOP

- Pre-freeze deterministic tests **PASS 25/25**; Task 1 audit **PASS 98/98**; repair defect audit **PASS 15/15**; v2 exact-equivalence parity **PASS** (full heavy task: max metric diff `2.98e-8`, alpha diff `0`, closure `4.44e-16`); independent verifier **PASS 47/47, 0 failures** (frozen hashes unchanged, original task outputs preserved, all 1,440 repaired task structural/count/label/alpha checks, structural/direct-fit parity, aggregate/classification recomputation, privacy/public safety and cap checks).
- Conservative resources: **14.999 CPU core-hours** (cap 150; repaired simulation worker 4.932 + conservative previous attempts 8.565 + prep/analysis allowance), max workers 8 (cap 8), max recorded single-worker RSS 1.383 GB (<48 GB; 8-worker sum ~11 GB), GPU 0, downloads 0, new participant data/checkpoints 0, incremental private storage **3.288 GB** (cap 12 GB; includes quarantined originals and hardlink double-count conservatively).
- **STOP after ICME-R12H-R.** No R13/R14 execution, manuscript drafting, new mitigation search, NeuroBOLT/dataset-branch access or new participant data. All prior R10–R12G artifacts/decisions/exposures remain preserved.
