# P6-D — External-Replication Proposal

Status: **NOT ISSUED — `P6D_BLOCKED_FEASIBILITY_BEFORE_REAL_DATA_EXECUTION`.** Created `2026-12-20T22:56:29Z`.

## Reason no external-replication proposal is issued

The original amended P6-D mechanistic scope could not pass the mandatory pre-real-data feasibility gate within the authorized A6000 GPU ≤1 GPU-hour cap because the literal 192-allocation `UBM_fullrecord_vs_training_scaler` intervention requires at least ~1.10–1.16 forward-only GPU-hours (plus model loading, preprocessing, per-allocation scaler estimation, window construction, I/O and verification) and ~3.49 GB of per-allocation features for independent replay, while the frozen planning ledger assumed a 46 MB single cache. In addition, the transductive_full501 multi-scan aggregation contract and the UBM allocated-segment sample definition are unresolved. Per the task instructions and AGENTS stop rule, P6-D execution stopped before real-data access and no scientific/mechanistic/external claim or external-cohort protocol is justified.

## Requirements before any future external-replication proposal

1. Resolve the P6-D feasibility/contract blockers through explicit researcher decision and versioned protocol/resource freeze (clarified transductive aggregation, exact UBM allocated-segment definition, and adequate GPU/storage authorization or explicitly approved reduced/deferred UBM scope).
2. Complete P6-D Task 1 diagnostics and Task 2 interventions with synthetic verification, representative real-data smoke qualification and independent complete-matrix replay; report all negative/contradictory findings without rescue.
3. Only after verified P6-D Task 3 synthesis may a separate external-cohort protocol proposal be prepared, and only if a representation meets discovery evidence criteria and is not solely an alpha-boundary/regularization artifact. Any external protocol requires untouched independent participants/scans, explicit researcher authorization, fresh pre-access freeze, resource ledger and role/lock guards.
4. Preserve development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, UBM/Brain-OF limitations and P7-A1a `TECHNICAL_NO_GO`. No external payload acquisition, no P7 execution, no automatic progression. **STOP; P7 remains NOT AUTHORIZED.**
