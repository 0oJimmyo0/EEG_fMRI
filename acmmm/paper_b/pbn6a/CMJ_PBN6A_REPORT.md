# PB-N6A — Candidate and Prefix Reconstruction

**Status:** `VERIFIED` (technical verification; executor-only; development-only sbj_1..sbj_17)

## Scope executed

- Recovered authoritative PB-N3B splits/rotations, PB-N3C checkpoints/standardized caches, PB-N3D reference offsets/thresholds, PB-N4 reference histories/candidate targets, PB-N5B sparse authorization semantics.
- Frozen pre-score protocol: `acmmm/paper_b/pbn6a/CMJ_PBN6A_E_PROTOCOL_FROZEN.json` (SHA-256 `3930c968b4d741157ea0c5924ac979e2c8f353f47c38b95b75d516f93fc656ad`), committed before any PB-N6 outcome scoring; startup checklist/job manifest/resource ledger/execution state under `acmmm/paper_b/pbn6/`.
- Implemented separate diagnostic counterfactual path and legal deployable path in `pbn6_core.py`: candidate rollouts `L_j` and utilities `U_j=L_ref-L_j`; pre-read prefix hidden states under no earlier read; legal `LegalDecisionFeatures`/`DeployableBlockDecider` sequentially consuming only nominal rows; `SparseVisualStore` fetch-only authorized visual projection; strict no diagnosis-array exposure to policies.
- Inspected pinned official references (WEAR, OptStopRandNN, CAPE, AdaMML) and recorded correspondence/differences in `acmmm/paper_b/pbn6/CMJ_PBN6_SOURCE_CORRESPONDENCE.md`; no competitor reproduction or equivalence claim.

## Verification

- Unit/synthetic tests `test_pbn6a.py`: **6/6 PASSED** (`CMJ_PBN6A_UNIT_TESTS_RECEIPT.json`). Exhaustive K=2..6 candidate offsets/blocks; forced-final behavior; zero utility/ties; terminal support and incomplete final-block retention; prefix bulk-vs-sequential; episode boundaries; sparse authorization; future-inertial and unacquired-visual corruption invariance; diagnostic-array unreachability; PB-N5B parity.
- Max observed synthetic errors: candidate CE parity `0.0`; candidate sparse vs frozen `2.16e-07`; prefix bulk vs sequential `4.02e-07`; deployable vs diagnostic features `0.0`; corruption invariance `0.0`; PB-N5B sparse parity `0.0`; recurrent episode `2.38e-07`; tolerance violations `0`.
- Real-data parity `verify_pbn6a.py`: **VERIFIED** (`CMJ_PBN6A_VERIFICATION_RECEIPT.json`), rotation0/seed2027 development participant, K={2,3,5,10}: candidate CE max abs `2.84e-06` (within declared float32 compatible atol=1e-6, rtol=1e-5; zero violations), utilities max abs `0.0`, block recurrent history/logits vs compatible dense block engine `0.0`, full-sequence sparse vs dense `0.0`, PB-N5B sparse parity `0.0`, unacquired-visual corruption `0.0`, fetch authorization exact, tolerance violations `0`.
- Diagnostic note: PB-N4 reference-history full-sequence chunking differs from block-by-block recurrent execution by up to ~4e-06 in float32 hidden states (GRU chunk-composition numerics); recorded for transparency, not masked; compatible-execution parity is exact `0.0` and protocol tolerance is not relaxed.

## Artifacts

`acmmm/paper_b/pbn6a/CMJ_PBN6A_E_PROTOCOL_FROZEN.json`, `pbn6_core.py`, `test_pbn6a.py`, `verify_pbn6a.py`, receipts above; `acmmm/paper_b/pbn6/` startup/governance JSON and source correspondence. No private data/weights/labels/logits committed.
