# A3-10B-R Independent Source-Level Verification Report

**Status:** `A3_10B_R_VERIFY_VERIFIED`  
**Verifier:** `a3_10b_r_verify.py` (`zero_production_imports=True`, `no_derived_csv_inputs_for_primary=True`)  
**Receipt:** `receipts/A3_10B_R_VERIFY_RECEIPT.json`  

## Checks
- `all_7_sentinels_rejected`: `True`
- `all_840_runs_reconstructed_from_raw_logits`: `True`
- `authoritative_manifest_171_blocks_5472_rows_10_shapes`: `True`
- `correction_protocol_hash_valid`: `True`
- `dist_masks_2736_each_exact`: `True`
- `mean_seed_and_assignment_reproduce_primary`: `True`
- `raw_primary_and_rr_stat_parity`: `True`
- `transfer_diagnostics_spot_checks_exact`: `True`

## Explicit Rejection Sentinels (`7/7`)
- `halved_contrast_rejected`: `True`
- `missing_blocks_dropped_rows_rejected`: `True`
- `missing_distinguishing_mask_rejected`: `True`
- `normalization_error_rejected`: `True`
- `reversed_distinguishing_mask_rejected`: `True`
- `row_target_misalignment_rejected`: `True`
- `wrong_shape_mapping_rejected`: `True`

- Runs reconstructed from raw logits: `840/840`
- Max stat error vs corrected receipt: `0.000e+00`
- Max mean seed/assignment reproduction error: `8.327e-17`
- Max transfer spot-check error: `1.110e-16`
- Elapsed: `1.35` s, CPU: `1.18` s
