# A3-9F Independent Verification Report
**Status:** `A3_9F_VERIFY_VERIFIED`  
**Protocol SHA-256:** `8da8d4e17b4a6bd472c3423fcfdf1f08fc6fdffc298941f75201b0ea3f41af30`  
**Analysis receipt SHA-256:** `28a8d14d7e433a726069c56baa1d9d489b53ff4c5c41cfabcea6d66b1a70e572`  
**Errors:** `0`  
**Elapsed / CPU:** `51.51` s / `51.02` CPU-s

## Checks

| Check | Result |
|---|---|
| `all_verification_checks_passed` | `True` |
| `endpoint_reuse_forward_parity` | `True` |
| `endpoint_support_parity_manifest` | `True` |
| `orderings_independently_reconstructed` | `True` |
| `preserved_historical_artifacts_unchanged` | `True` |
| `protocol_and_statuses` | `True` |
| `public_reports_receipts_sanitized` | `True` |
| `representative_training_replays` | `True` |
| `supports_independently_reconstructed` | `True` |
| `training_runs_and_reuse_verified` | `True` |

## Recomputed amounts
- Counts: {'coverage_rows': 72, 'metric_points_epoch20_checked': 540, 'qresponse_rows_checked': 2700, 'replay_runs': 3, 'support_specs_checked': 270, 'unique_support_hashes': 220}.
- Endpoint forward max abs logit diff `0.00e+00`; representative replays:
  - `1027|down|a1|k20|texture_diff`: pass `True`, max state diff `0.00e+00`, max eval logit diff `0.00e+00`.
  - `3407|up|a2|k100|color_diff`: pass `True`, max state diff `0.00e+00`, max eval logit diff `0.00e+00`.
  - `42|up|a0|k1|color_diff`: pass `True`, max state diff `0.00e+00`, max eval logit diff `0.00e+00`.
