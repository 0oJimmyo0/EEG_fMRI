# PB-N6B — Information Availability Diagnostics

**Status:** `VERIFIED` (executor-only; development-only sbj_1..sbj_17; descriptive only; no gate/decision)

## Scope and implementation

- Frozen protocol executed unchanged: `acmmm/paper_b/pbn6a/CMJ_PBN6A_E_PROTOCOL_FROZEN.json` SHA `3930c968...`.
- All 4 rotations × 3 seeds × K={5,10} completed (12 Slurm A6000 jobs; 12 private receipts; public aggregate `CMJ_PBN6B_RESULTS.json`, 899 KB). Full per-pair/participant private metrics and prediction arrays under authorized private root `pbn6/`.
- Evidence classes E0, E1, E2, E2-delay, E3, E4, E5 fitted as separate ridge models per K/rotation/seed/pair/evidence class (alpha=1, intercept=True, fit-only standardized continuous features, constant scales replaced by 1, pair/timing constant columns algebraically zeroed). E3/E4 used cached Gram dual ridge; dual check vs sklearn primal max abs diff `1.16e-14` (unit tests); E5 privileged exact D_ab feature only.
- Shuffled supervision: within-participant whole-block permutation of `(B_p,K)` loss vectors using exact key `[6201, seed, rotation, K, participant_num]`; applied to E0–E4; exact keys/permutation hashes in private receipts, template in public results. E5 unshuffled diagnostic.
- No deployable arm received diagnostic arrays; PB-N6B is diagnostic only.

## Independent verification

- `test_pbn6b.py`: **4/4 PASSED** (`CMJ_PBN6B_UNIT_TESTS_RECEIPT.json`): feature nesting/dimensions, E2 a=0 information-null duplication, E2-delay index mapping, E3/E4 flattening, dual-vs-sklearn ridge, E5 formula, ties/undefined denominators, pooled within-pair R² selection, shuffle keys, fold isolation, target sign convention.
- `verify_pbn6b.py` (no production policy/target/metric imports; independent model/forward/reference-history/candidate-loss/feature/metrics implementation): **VERIFIED** (`CMJ_PBN6B_INDEPENDENT_REPLAY_RECEIPT.json`): all 12 budgets metrics/aggregates recomputed with max abs diff `0.0`; 96 deterministic sampled blocks regenerated candidate losses with max abs diff `0.0`; target sign, feature support/invariance, fold isolation/block counts, shuffle keys/permutation hashes, E2/E2-delay identities, E5 full closed-form predictions all verified; failure count 0.
- Historical verifier bugs/failures preserved in `CMJ_PBN6B_FAILURE_RECORD.json` (previous receiver `prev_age` +1 bug; candidate loss batch-shape incompatibility resolved by compatible chunked batcher; no tolerance relaxation). Failed/retried jobs counted in ledger.

## Key factual results (overall17, a>0 primary, participant means; descriptive only)

| K | Evidence (true) | Realized gain vs b | Regret | MSE | Sign acc | Utility-weighted sign acc | Pooled within-pair R² |
|---|---|---|---|---|---|---|---|
| 5 | E0 | 0.02444 | 0.08132 | 0.1831 | 0.609 | 0.561 | -0.01 |
| 5 | E1 | 0.01668 | 0.08908 | 0.2283 | 0.515 | 0.520 | -0.35 |
| 5 | E2 | 0.01601 | 0.08976 | 0.2941 | 0.509 | 0.515 | -0.83 |
| 5 | E2-delay | 0.01615 | 0.08962 | 0.2496 | 0.511 | 0.516 | -0.50 |
| 5 | E3 | 0.01563 | 0.09014 | 0.5214 | 0.509 | 0.516 | -2.47 |
| 5 | E4 | 0.01854 | 0.08722 | 0.4659 | 0.514 | 0.536 | -2.10 |
| 5 | E5 (diagnostic) | 0.10576 | 0.00000 | 0.0000 | 0.996 | 1.000 | 1.00 |
| 10 | E0 | 0.02657 | 0.08151 | 0.1745 | 0.593 | 0.566 | -0.01 |
| 10 | E1 | 0.01772 | 0.09036 | 0.2886 | 0.512 | 0.520 | -0.86 |
| 10 | E2 | 0.01659 | 0.09149 | 0.5748 | 0.508 | 0.515 | -3.00 |
| 10 | E2-delay | 0.01708 | 0.09100 | 0.4798 | 0.508 | 0.516 | -2.31 |
| 10 | E3 | 0.01444 | 0.09364 | 3.7120 | 0.502 | 0.503 | -26.28 |
| 10 | E4 | 0.02106 | 0.08702 | 0.2661 | 0.516 | 0.542 | -0.71 |
| 10 | E5 (diagnostic) | 0.10808 | 0.00000 | 0.0000 | 0.994 | 1.000 | 1.00 |

- **Primary E2−E1 held-out realized CE gain** (a>0 participant paired difference, overall17): K5 mean `-0.000676` (5/17 positive, 95% bootstrap CI `[-0.001915, 0.000530]`); K10 mean `-0.001130` (6/17 positive, CI `[-0.002328, -0.000016]`). Negative primary headroom diagnostic; no gate or research decision taken; proceeding automatically per protocol.
- E2−E1 also reports regret/MSE/sign accuracy/utility-weighted sign accuracy/pooled R² and rotation-level paired contrasts for all evidence classes, modes, a>0 primary and a=0 information-null control, plus shuffled E0–E4 supervision and per-a/per-b/per-gap strata in `CMJ_PBN6B_RESULTS.json`.
- Ties and undefined denominators are reported explicitly in results (tie counts/fractions and defined/undefined participant counts; pooled within-pair R² undefined handling). Observed pooled within-pair R² is negative; MSE degraded for E3 high-dimensional ridge, especially K10; E5 exact-D diagnostic near-perfect as expected.

## Artifacts

Public: `pbn6b/run_pbn6b.py`, `profile_pbn6b.py`, `test_pbn6b.py`, `aggregate_pbn6b.py`, `verify_pbn6b.py`, `CMJ_PBN6B_PROFILE_RECEIPT.json`, `CMJ_PBN6B_UNIT_TESTS_RECEIPT.json`, `CMJ_PBN6B_RESULTS.json`, `CMJ_PBN6B_INDEPENDENT_REPLAY_RECEIPT.json`, `CMJ_PBN6B_FAILURE_RECORD.json`, this report. Private: receipts, prediction npz, verification details, logs/jobs under authorized `pbn6/`.
