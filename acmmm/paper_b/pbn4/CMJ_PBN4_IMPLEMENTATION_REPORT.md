# PB-N4 — Exchange-Value Learning

**Status:** `VERIFIED` (after documented aggregate schema repair; no retraining)  
**Scope:** For each rotation, seed (2027–2029), and K={2,3,5,10}, policies fitted on policy-fit group only; frozen PB-N3C backbones; diagnostic label oracle; closed-loop primary evaluation plus separate optimistic reference-history diagnostic. No evaluation-group fitting.

## Implemented methods

- Reference history/block targets: frozen optimized periodic offset from PB-N3D; complete blocks only; incoming GRU state, current standardized inertial features, row diff norm, pre-acquisition age; candidate offsets repeat block from identical incoming state; target `Delta_j = CE_ref_block - CE_cand_block` (block mean natural-log CE); labels offline only.
- Policies: A timing-only regression (`age/10` + one-hot offset, OLS); B Ridge utility regression (standardized 730 pre-decision + normalized offset, one-hot, feature-by-offset interactions, alpha=1, fit_intercept=True, policy-fit standardization); C MLP utility (128/64 ReLU, scalar, MSE, AdamW lr1e-3 wd1e-4, batch256, 20 epochs); D MLP oracle-action imitation (block-level standardized 730 input, 128/64 ReLU, K-way CE); E label-informed block oracle diagnostic only, independently recomputing candidate losses from its own realized history.
- Deployment: max predicted utility with reference-offset tie then lowest index; imitation max class probability (ties lowest index); true closed-loop rollout recomputes recurrent history; optimistic reference-history diagnostic reported separately.
- Private policy weights/std stats saved under authorized private root; public results aggregate only.

## Repair record (preserved)

- Initial aggregate omitted `campaign_spec_sha256`, causing `independent_replay_pbn4.py` `KeyError`. Root cause confirmed in `aggregate_pbn4.py`; verifier requirement was correct.
- Preserved failed aggregate and record: `CMJ_PBN4_RESULTS_FAILED_V1.json`, `CMJ_PBN4_AGGREGATE_FAILURE_RECORD.json`.
- Added verified frozen spec hash (`b93368a0...`) to aggregate, added schema/hash validation and regression tests (`test_pbn4_schema.py`: 3/3 passed), regenerated aggregates from existing 12 private outputs; **no retraining or methodology change**.

## Verification

- Existing 12/12 PB-N4 Slurm tasks completed; private outputs intact.
- Unit tests `5/5 PASSED` (`CMJ_PBN4_UNIT_TESTS_RECEIPT.json`); schema tests `3/3` passed.
- Independent replay without production imports **10/10 checks `VERIFIED`**, failure_count 0: all 12 rotation/seed outputs, budgets K, private/confusion-matrix metric recomputation, exact visual counts=blocks, private policy-weight hashes, reference-param hash matches PB-N3D, split isolation, public aggregate matches, privacy, direct-rollout candidate-loss test presence.
- Resource accounting in `CMJ_PBN4_RESOURCE_ACCOUNTING.json` from Slurm job `15474183` (12 tasks, max 2 concurrent A6000).

## Artifacts under `acmmm/paper_b/pbn4/`

`pbn4_core.py`, `run_pbn4.py`, `aggregate_pbn4.py`, `test_pbn4.py`, `test_pbn4_schema.py`, `independent_replay_pbn4.py`, `CMJ_PBN4_RESULTS.json`, `CMJ_PBN4_RESULTS_TABLE.csv`, `CMJ_PBN4_RESULTS_FAILED_V1.json`, `CMJ_PBN4_AGGREGATE_FAILURE_RECORD.json`, `CMJ_PBN4_UNIT_TESTS_RECEIPT.json`, `CMJ_PBN4_INDEPENDENT_REPLAY_RECEIPT.json`, `CMJ_PBN4_RESOURCE_ACCOUNTING.json`, `CMJ_PBN4_VERIFICATION_RECEIPT.json`, this report. Private data/policies outside Git.
