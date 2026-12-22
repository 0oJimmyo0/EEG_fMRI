# PB-N6C — Sequential Acquisition Policies C1/C2/C3

**Status:** `VERIFIED` (executor-only; development-only sbj_1..sbj_17; descriptive only)

## Scope executed

- Implemented three deployable time-specific policies per rotation/seed/K/decision time with E2 features at current t (pair identifiers dropped; timing represented by t-specific model):
  - **C1**: rolling utility ridge on remaining `L_j - L_(K-1)`, final relative loss 0, earliest argmin tie rule, reconsider at t+1.
  - **C2**: sequential-advantage ridge with participant-isolated OOF auxiliary backward induction, continuation identity `J_(t+1)`, targets `D_t=L_(J_(t+1))-L_t`, acquire iff predicted `>0`, zero waits, final forced.
  - **C3**: same OOF backward induction with PB-N4 scalar MLP recipe (128/64 ReLU, MSE, AdamW lr=1e-3 wd=1e-4, batch 256, exactly 20 epochs, deterministic seed keys `[6304,seed,rotation,K,3,t,aux_key]` / epoch `[6303,seed,rotation,K,3,t,aux_key,epoch]`).
- Separate diagnostic/deployable paths; deployable evaluation uses legal `DeployableBlockDecider` features and `SparseVisualStore` exactly one authorized visual read per block; labels only posthoc for metrics/diagnostics.
- Primary evaluation on own evolving closed-loop history for all 4 rotations × 3 seeds × K={5,10}; fixed-reference-history optimistic diagnostics reported separately.
- Synthetic/unit verification `test_pbn6c.py`: **5/5 PASSED** (`CMJ_PBN6C_UNIT_TESTS_RECEIPT.json`): analytic enumerated optimal actions for C1/C2, future-evidence strict improvement case, tie/zero/forced-final rules, OOF backward target formula exact (max diff `0.0`), held-out participant isolation exact (`0.0` parameter diff), MLP recipe determinism/key contract, legal feature variant parity, no diagnostic exposure.
- Independent artifact verification `verify_pbn6c.py` (no production policy/target/metric imports): **VERIFIED** (`CMJ_PBN6C_VERIFICATION_RECEIPT.json`), failure count 0, 12 rotation/seed receipts and all arms present, metrics reconstructed from private logits max abs error `1.11e-16`, action/offset/forced-final/support counts/sparse authorization exact, bundle hashes/final model shapes/fold isolation verified.

## Key closed-loop results (overall17, seeds averaged within participant; descriptive only)

| K | Arm | Closed-loop Macro-F1 | Mean CE | Forced-final frac | Fixed-ref Macro-F1 | Fixed-ref CE |
|---|---|---|---|---|---|---|
| 5 | C1 | 0.6568 | 1.2788 | 0.229 | 0.6627 | 1.2518 |
| 5 | C2 | 0.6573 | 1.2691 | 0.145 | 0.6635 | 1.2471 |
| 5 | C3 | 0.6573 | 1.2614 | 0.081 | 0.6631 | 1.2482 |
| 10 | C1 | 0.6397 | 1.3556 | 0.047 | 0.6393 | 1.3509 |
| 10 | C2 | 0.6416 | 1.3400 | 0.006 | 0.6419 | 1.3414 |
| 10 | C3 | 0.6386 | 1.3515 | 0.008 | 0.6406 | 1.3452 |

- All arms use identical retained rows/complete K-blocks, one visual read per block, visual accounting bytes `B*2048*4` cached float32; controller/offset/query timing logged privately and aggregated publicly.
- Primary/fixed-reference paired results, calibration summaries, transition diagnostics, sparse accounting, and per-rotation tables in `CMJ_PBN6C_RESULTS.json`.
- No confirmatory significance or research decision is claimed; PB-N6C feeds PB-N6D/E comparative evaluation.

## Artifacts

Public: `pbn6_policy_core.py`, `run_pbn6c.py`, `test_pbn6c.py`, `verify_pbn6c.py`, `aggregate_pbn6c.py`, `CMJ_PBN6C_RESULTS.json`, `CMJ_PBN6C_UNIT_TESTS_RECEIPT.json`, `CMJ_PBN6C_VERIFICATION_RECEIPT.json`, this report. Private: 12 receipts, policy bundles, OOF targets, logits/actions, logs under authorized `pbn6/`.
