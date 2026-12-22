# PB-N6D — Controls and Ablations

**Status:** `VERIFIED` (executor-only; development-only sbj_1..sbj_17; descriptive only)

## Scope executed

- Ran all 4 rotations × 3 seeds × K={5,10} with identical K-row block support, retained rows, one visual read per block, sparse authorized execution, and frozen historical rules.
- New learned ablations refit all auxiliary/final models under their own feature/target definitions:
  - C2_E1_only (E1 at every time, timing retained via time-specific model)
  - C2_no_GRU (all GRU state features removed)
  - C2_delayed (one-step delayed appended evidence, `max(0,t-1)`)
  - C2_shuffled (within-participant shuffled whole-block loss vectors in auxiliary + final targets, exact key `[6201,seed,rotation,K,participant_num]`)
  - myopic_ridge (direct `L_(K-1)-L_t` time-specific ridge, no learned continuation)
- Historical controls rerun with frozen rules: optimized periodic, uniform random historical 10 global-offset replicates, frozen entropy and signal-change heuristics, frozen PB-N4 B_ridge / C_mlp_utility commitment controllers.
- Diagnostic-only label-informed exact minimum-block-CE oracle evaluated on its own evolving inherited history (earliest-offset ties), one read per block; never deployable.
- Reported offsets/arrival distributions, forced-final fraction, transition/nontransition diagnostics (posthoc labels only), candidate-value calibration summaries, delayed-evidence sensitivity (C2 vs C2_delayed blockwise action agreement / offset-distribution L1 / forced-final shift), and sparse controller runtime/accounting.
- Historical metric parity against stored PB-N3D/PB-N4 metrics: **max abs diff 0.0** for all rerun controls, exact support/config/seeds
- `test_pbn6d.py`: **1/1 PASSED** (oracle candidate CE vs frozen candidate path max diff `1.54e-07`).
- `verify_pbn6d.py`: **VERIFIED**, metric reconstruction max abs diff `2.22e-16`, historical parity max `0.0`, failure count `0`.
- Preserved correction: optimized-periodic and uniform-random receipts initially carried false authorization flags because the historical-control check erroneously required `proj_calls==B` rather than chunk projection calls; independent sparse forward verification corrected flags only (204 participant-budget flags; metrics/actions/logits/predictions unchanged), recorded in `CMJ_PBN6D_PERIODIC_FLAG_CORRECTION.json` and `CMJ_PBN6D_FAILURE_RECORD.json`.

## Key closed-loop results (overall17, seeds/repetitions averaged within participant; descriptive only)

| K | Arm | Macro-F1 | Mean CE | Forced-final frac |
|---|---|---|---|---|
| 5 | optimized_periodic | 0.6623 | 1.2539 | 0.235 |
| 5 | uniform_random_historical_10 | 0.6607 | 1.2627 | 0.267 |
| 5 | entropy_heuristic | 0.6628 | 1.2745 | 0.762 |
| 5 | signal_change_heuristic | 0.6596 | 1.2592 | 0.673 |
| 5 | PB_N4_B_ridge | 0.6582 | 1.2755 | 0.246 |
| 5 | PB_N4_C_mlp | 0.6599 | 1.2645 | 0.230 |
| 5 | C1 | 0.6568 | 1.2788 | 0.229 |
| 5 | C2 | 0.6573 | 1.2691 | 0.145 |
| 5 | C3 | 0.6573 | 1.2614 | 0.081 |
| 5 | C2_E1_only | 0.6572 | 1.2679 | 0.140 |
| 5 | C2_no_GRU | 0.6554 | 1.2750 | 0.143 |
| 5 | C2_delayed | 0.6569 | 1.2719 | 0.119 |
| 5 | C2_shuffled | 0.6562 | 1.2719 | 0.053 |
| 5 | myopic_ridge | 0.6576 | 1.2735 | 0.223 |
| 5 | exact_min_block_CE_oracle (diagnostic) | 0.7471 | 0.8960 | 0.147 |
| 10 | optimized_periodic | 0.6386 | 1.3567 | 0.078 |
| 10 | uniform_random_historical_10 | 0.6399 | 1.3482 | 0.120 |
| 10 | entropy_heuristic | 0.6428 | 1.3562 | 0.662 |
| 10 | signal_change_heuristic | 0.6387 | 1.3421 | 0.605 |
| 10 | PB_N4_B_ridge | 0.6425 | 1.3491 | 0.056 |
| 10 | PB_N4_C_mlp | 0.6371 | 1.3507 | 0.168 |
| 10 | C1 | 0.6397 | 1.3556 | 0.047 |
| 10 | C2 | 0.6416 | 1.3400 | 0.006 |
| 10 | C3 | 0.6386 | 1.3515 | 0.008 |
| 10 | C2_E1_only | 0.6383 | 1.3457 | 0.008 |
| 10 | C2_no_GRU | 0.6403 | 1.3544 | 0.007 |
| 10 | C2_delayed | 0.6392 | 1.3521 | 0.006 |
| 10 | C2_shuffled | 0.6405 | 1.3501 | 0.003 |
| 10 | myopic_ridge | 0.6370 | 1.3523 | 0.023 |
| 10 | exact_min_block_CE_oracle (diagnostic) | 0.7386 | 0.9304 | 0.058 |

- Delayed-evidence sensitivity overall17: K5 C2/C2_delayed blockwise action agreement `0.6052`, offset-distribution L1 `0.0946`, forced-final difference `-0.0256`; K10 agreement `0.4479`, L1 `0.2696`, forced-final difference `-0.0002`.
- Full per-arm rotation/overall summaries, offset distributions, transition/nontransition diagnostics, calibration summaries, runtime/sparse accounting, and historical parity evidence in `CMJ_PBN6D_RESULTS.json`, `CMJ_PBN6D_VERIFICATION_RECEIPT.json`, and `CMJ_PBN6D_PERIODIC_FLAG_CORRECTION.json`.
- No confirmatory significance, research decision, or recommendation is claimed.

## Artifacts

Public: `historical_controls.py`, `run_pbn6d.py`, `test_pbn6d.py`, `verify_pbn6d.py`, `aggregate_pbn6d.py`, `correct_periodic_flag.py`, `CMJ_PBN6D_RESULTS.json`, `CMJ_PBN6D_UNIT_TESTS_RECEIPT.json`, `CMJ_PBN6D_VERIFICATION_RECEIPT.json`, `CMJ_PBN6D_PERIODIC_FLAG_CORRECTION.json`, `CMJ_PBN6D_FAILURE_RECORD.json`, this report. Private: 12 receipts, learned-arm bundles/OOF targets, logits/actions, logs under authorized `pbn6/`.
