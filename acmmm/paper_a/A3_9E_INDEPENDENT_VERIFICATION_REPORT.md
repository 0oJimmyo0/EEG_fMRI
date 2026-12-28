# A3-9E Independent Verification Report
**Status:** `A3_9E_VERIFY_VERIFIED`  
**Protocol SHA-256:** `547e66dfdbcd5ce05a25d0406c54125d9aaff336570f5fccb436f93b2a2a5694`  
**Analysis receipt SHA-256:** `bf59b85c7e6a383ea49cc300e343152e4fa16f9e92a06f4aa83d4d4854f5cb6c`  
**Comparisons / errors:** `872` / `0`  
**Elapsed / CPU:** `88.89` s / `88.02` CPU-s

## Checks

| Check | Result |
|---|---|
| `additive_bounds_recomputed` | `True` |
| `all_verification_checks_passed` | `True` |
| `forward_max_abs_logit_diff_le_1e5` | `True` |
| `identity_recomputed` | `True` |
| `preserved_historical_artifacts_unchanged` | `True` |
| `protocol_and_receipt_statuses` | `True` |
| `public_reports_receipts_sanitized` | `True` |
| `q0_ct_parity_recomputed` | `True` |
| `q1_swapped_head_control_recomputed` | `True` |
| `q_response_csv_hash` | `True` |
| `representative_training_replays` | `True` |
| `saved_states_forward_logits_consistent` | `True` |
| `secondary_csv_hash` | `True` |
| `standardization_recomputed` | `True` |
| `temperature_max_abs_diff_le_1e6` | `True` |
| `temperature_recomputed_from_saved_logits` | `True` |

## Forward, control and replay evidence
- Saved-state eval forward max abs logit diff `0.00e+00`, failures `0`; temperatures recomputed from saved calibration logits within tolerance.
- Recomputed controls: q0 state/logit diffs `0.0/0.0`; q1 max state/logit/score-sum `0.00e+00/0.00e+00/0.00e+00`, min complement prediction fraction `1.0`; additive max block violation `0.00e+00`, max aggregate U `-1.39e-05`; identity max residuals `{'diff': 2.6645352591003757e-15, 'uc': 1.7763568394002505e-15, 'ut': 1.7763568394002505e-15}`.
- Replay `ordinary|ADD2|color_diff|q0.5|seed42`: pass `True`, epochs `57`, selected `37`, max state/logit/secondary-logit diffs `0.00e+00/0.00e+00/0.00e+00`.
- Replay `ordinary|FUSE2|texture_diff|q0.5|seed42`: pass `True`, epochs `30`, selected `10`, max state/logit/secondary-logit diffs `0.00e+00/0.00e+00/0.00e+00`.
- Replay `swapped_head|FUSE2|texture_diff|q1|seed42`: pass `True`, epochs `21`, selected `1`, max state/logit/secondary-logit diffs `0.00e+00/0.00e+00/0.00e+00`.
