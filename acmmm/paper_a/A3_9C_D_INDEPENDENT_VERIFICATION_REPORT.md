# A3-9C-D Independent Verification Report
**Status:** `A3_9C_D_VERIFY_VERIFIED`  
**Protocol SHA-256:** `407a71fb4ee60bd4192ad32e5df06b7f36e2980d886dca4a4e8212d46fb91c87`  
**Results receipt SHA-256:** `7c4c123834b85e9522a77ac821f2fccad922f5db07e06c3445a48847357115f8`  
**Elapsed/CPU:** `69.20` s / `199.21` CPU-s
## Verification checks
| Check | Result |
|---|---|
| `all_verification_checks_passed` | `True` |
| `balance_pairs_reconstructed` | `True` |
| `cosine_verification_recomputed` | `True` |
| `cpu_only_no_gpu_used` | `True` |
| `familiar_S_metrics_recomputed` | `True` |
| `familiar_blocks_reconstructed_disjoint` | `True` |
| `matched_epoch_update_comparisons_recomputed` | `True` |
| `private_metadata_hash` | `True` |
| `protocol_and_preflight_pins` | `True` |
| `public_reports_receipts_sanitized` | `True` |
| `replay_parity_epoch20_and_secondary` | `True` |
| `saved_checkpoint_score_alignment_all_runs` | `True` |
| `speaker_id_probes_recomputed` | `True` |
| `split_reconstructed_recording_disjoint` | `True` |
| `step2_metrics_recomputed` | `True` |
| `step3_metrics_recomputed` | `True` |

## Recomputed amounts
- Saved-checkpoint alignment: 870 forward checks, max abs logit diff `0.0e+00`, failures `0`.
- Replay parity: max abs diff `0.0e+00`, errors `0`.
- Metric aggregates: 180 supports compared, max abs difference `0.0e+00`, errors `0`, matched-comparison errors `0`.
- Split/pairs/blocks reconstruction: all hashes/balance/disjointness verified; familiar blocks 154 fit / 98 test, fit excludes probe_test `True`.
- Probes: audio n_iter refit/receipt `608/623`, max saved-proba diff `1.3e-06`; video `876/905`, max saved-proba diff `8.6e-06` (same predictions/metrics; optimizer trajectory tolerance documented). Cosine verification recomputed with 0 errors.
- Private stage `private_acmmm_stage_paper_a_a3_9c_d`: 322 files, 93162690 bytes (`88.85` MiB); public leak files `0`.
