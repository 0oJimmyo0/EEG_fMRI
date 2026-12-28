# A3-9D Independent Verification Report
**Status:** `A3_9D_VERIFY_VERIFIED`  
**Protocol SHA-256:** `2adb3b00d8ba44e42d44d0e0ef4dcf65bcfad478cd94eda105aca0b5ecb58136`  
**Posterior receipt SHA-256:** `106795435295a973ae4404d42463d611389c8e2bdcbab7397c212b17a74b774b`  
**CoMM construction receipt SHA-256:** `4ad7aadfee6c08d0e37cbe196ad45ac0fbc0c0aa3f2d21b5b3a25b4d2c0240b0`  
**Erratum receipt SHA-256:** `60146291295f1212c52755f872deb0625b455fa37cbff3f72df19a321eed25f0`  
**Elapsed / CPU:** `13.10` s / `13.02` CPU-s
## Checks

| Check | Result |
|---|---|
| `all_verification_checks_passed` | `True` |
| `comm_manifests_certificates_recomputed` | `True` |
| `comm_receipt_status` | `True` |
| `erratum_counts_and_file` | `True` |
| `posterior_metrics_recomputed` | `True` |
| `posterior_receipt_status` | `True` |
| `preserved_historical_artifacts_unchanged` | `True` |
| `protocol_pin` | `True` |
| `public_reports_receipts_sanitized` | `True` |

## Recomputed counts
- Posterior comparisons: `41`; CoMM recomputed assertions: `3333`; errors `0`.
- Preserved historical artifacts unchanged: all 10 public + 18 private files in the freeze receipt hash/byte verified; A3-9C run metadata combined hash verified via erratum counts (59/70 epoch2; primary 35/35, sensitivity 24/35).
- CoMM verifier independently re-derived inventory selection/exclusions, all five nested assignments (constraints, hashes, balances), all 35 support arrays from original A3-8G manifests (fields, row order, weights, labels, states, images), construction certificates, nuisance lookup cells, fixed-role rows/certificates, and private manifest hashes; `3,333` checks with 0 errors.
- Public docs/receipts contain no private absolute path tokens.
