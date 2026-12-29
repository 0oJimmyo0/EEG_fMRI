# A3-10B Independent Verification Report

**Status:** `A3_10B_VERIFY_VERIFIED`  
**Verifier:** `a3_10b_verify.py` (`zero_production_imports=True`)  
**Receipt:** `receipts/A3_10B_VERIFY_RECEIPT.json`  

## Checks
- `add2_bounds_and_state_identities_valid`: `True`
- `all_840_runs_complete_and_masses_exact`: `True`
- `grouped_pandas_primary_and_rr_stat_parity`: `True`
- `k10_shape_matched_schedule_reconstructed`: `True`
- `mean_seed_and_assignment_reproduce_primary`: `True`
- `paired_init_hashes_exact`: `True`
- `preserved_historical_artifacts_unchanged`: `True`
- `protocol_freeze_valid`: `True`
- `representative_standalone_replays_exact`: `True`
- `tamper_controls_all_rejected`: `True`
- `transfer_diagnostics_identities_exact`: `True`

- Meta files checked: `840`/840
- Max grouped-pandas stat error: `0.000e+00`
- Max mean seed/assignment reproduction error: `4.077e-17`
- Max transfer-gap identity error: `2.984e-16`
- Tamper suite: `6/6` rejected
- Representative standalone exact replays: `2/2` passed (`max_eval_logit_diff=0.0`)
- Elapsed: `37.18` s, CPU: `36.87` s
