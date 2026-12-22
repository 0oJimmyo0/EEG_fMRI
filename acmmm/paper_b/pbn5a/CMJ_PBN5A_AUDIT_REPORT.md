# PB-N5A — Independent Implementation Fidelity Audit

**Status:** `VERIFIED`  
**Scope:** Independent reconstruction of all frozen policy trajectories for all 4 rotations × 3 seeds × K={2,3,5,10}; no backbone retraining or outcome-output modification.

## Findings

- Metadata/provenance audit (`CMJ_PBN5A_METADATA_AUDIT_RECEIPT.json`) passed **8/8** checks: 17-participant partition and role rotations; normalization recomputed independently from raw source features for backbone-training participants only (max stored/float32 differences within tolerance, std floor 1e-6); half-open midpoint labels and conflict checks; 12 checkpoint SHA/meta provenance; PB-N3D offsets/random-offset PCG64 streams; PB-N4 policy SHA bindings; PB-N5 permutation/delayed counts.
- Independent trajectory audit (`CMJ_PBN5A_RESULTS.json`, `pbn5a/receipts/audit_rotation*_seed*.json`) imported **no production rollout or metric modules**, reconstructed checkpoint/backbone forward, reference-history rollouts, policy inference (ridge/MLP utility/imitation), age/mask logic, closed-loop and optimistic replay, and metrics from frozen features/labels/weights.
- **12/12 rotation/seed audit runs VERIFIED**; **1,428 trajectories** compared (optimized periodic, Ridge, MLP utility, oracle imitation; closed-loop and optimistic reference-history): max logit abs error `0.0`, action mismatches `0`, tolerance violations `0`, max hidden abs error `0.0`, max saved-metric abs error `0.0`.
- **1,008 deterministic sampled candidate blocks** (first/last complete blocks and first boundary-near blocks per policy-fit participant/rotation/seed/K) independently reconstructed with **0.0 max candidate CE error**.
- All specific audit areas covered: split/normalization/checkpoint provenance; temporal midpoint labels; GRU state propagation/reset; age/missing-mask handling; candidate target losses vs direct alternative rollouts; Ridge design/scaling/interactions/coefficients; MLP/imitation inputs/outputs/tie handling; closed-loop vs reference-history semantics; policy-data isolation/budget accounting; randomization/permutation/delayed-delivery semantics.

## Verifier coverage note and defects

- Prior PB-N4/PB-N5 independent replays established saved private metrics/aggregates, but did not independently reconstruct every policy action/logit/hidden state; PB-N5A closes this verification gap and finds **no implementation defect requiring code repair**.
- No historical outputs, frozen artifacts or methodology were changed. Frozen campaign spec SHA `48ab1834...` preserved.

## Artifacts

`CMJ_PBN5A_F_CAMPAIGN_SPEC_FROZEN.json`, `CMJ_PBN5A_F_CHECKLIST.json`, `run_pbn5a_metadata_audit.py`, `run_pbn5a_prod.py`, `independent_audit_pbn5a.py`, `aggregate_pbn5a.py`, `CMJ_PBN5A_METADATA_AUDIT_RECEIPT.json`, `CMJ_PBN5A_RESULTS.json`, `CMJ_PBN5A_VERIFICATION_RECEIPT.json`, this report. Private production/audit logs, logits, actions, hidden arrays and semantic candidate loss references under authorized `pbn5a/` private root.
