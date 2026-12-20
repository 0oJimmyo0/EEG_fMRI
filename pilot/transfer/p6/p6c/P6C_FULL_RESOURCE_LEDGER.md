# P6-C — Full Resource Ledger

Created `2026-12-20T22:16:41Z`. Cumulative caps include every P6-C Task-0/1 synthetic, failed verification attempt, independent verification, extraction, cache verification, pilot verification, production matrix, scoring, independent replay, report-build and closeout event. Caps: CPU ≤12 allocated core-hours; A6000 GPU ≤4 GPU-hours (max one concurrent, each GPU job ≤30 min); peak new P6-C private storage ≤10,000,000,000 B; zero new payload/checkpoint/source/dependency downloads; zero new checkpoints; zero neural training/fine-tuning; zero shared-environment edits; ACM MM isolated.

## Recorded P6-C private resource events (all counted)

| Phase | Job | Slurm job id | Wall seconds | Allocated CPU core-hours | Allocated GPU hours | Success |
|---|---|---|---|---|---|---|
| p6c_task1_synthetic_qualification | p6c_synth_qualify | 15459510 | 22.522 | 0.006256 | 0.006256 | True |
| p6c_task1_independent_verification | p6c_task1_independent_verify | 15459513 | 53.861 | 0.014961 | 0.000000 | False |
| p6c_task1_independent_verification | p6c_task1_independent_verify | 15459516 | 31.591 | 0.008775 | 0.000000 | True |
| p6c_task0_preaccess_freeze_attempt1_cancelled | p6c_setup | 15459559 | 11.000 | 0.003056 | 0.000000 | False |
| p6c_task0_preaccess_freeze | p6c_setup | 15459562 | 61.943 | 0.017206 | 0.000000 | False |
| p6c_task1_synthetic_qualification | p6c_synth_qualify | 15459563 | 10.357 | 0.002877 | 0.002877 | True |
| p6c_task1_independent_verification | p6c_task1_independent_verify | 15459564 | 32.870 | 0.009131 | 0.000000 | True |
| p6c_task0_preaccess_freeze | p6c_setup | 15459566 | 22.058 | 0.006127 | 0.000000 | True |
| p6c_random_feature_extraction | p6c_extract_F1 | 15459567 | 278.550 | 0.077375 | 0.077375 | False |
| p6c_random_feature_extraction | p6c_extract_F2 | 15459581 | 338.408 | 0.094002 | 0.094002 | True |
| p6c_cache_verification | p6c_cache_verify | 15459605 | 113.772 | 0.031603 | 0.000000 | False |
| p6c_cache_verification | p6c_cache_verify | 15459614 | 44.265 | 0.012296 | 0.000000 | True |
| p6c_pilot_verification | p6c_pilot_verify | 15459615 | 164.196 | 0.045610 | 0.000000 | True |
| p6c_random_matrix_production | p6c_matrix_w8 | 15459620 | 799.917 | 1.777593 | 0.000000 | True |
| p6c_scoring_failed | p6c_score | 15459656 | 105.782 | 0.029384 | 0.000000 | False |
| p6c_scoring | p6c_score | 15459658 | 49.166 | 0.013657 | 0.000000 | True |
| p6c_independent_replay | p6c_replay_w8 | 15459659 | 759.156 | 1.687014 | 0.000000 | False |
| p6c_independent_replay | p6c_replay_w8 | 15459680 | 648.538 | 1.441195 | 0.000000 | True |

- Recorded events: 18; cumulative allocated CPU `5.278119` / 12 core-h (headroom `6.721881`); cumulative A6000 GPU `0.180510` / 4 GPU-h (headroom `3.819490`); current private P6-C root storage `3,755,941,537` B / 10,000,000,000 B (headroom `6,244,058,463` B); files 526.

- Failed/superseded attempts explicitly counted: Task-1 independent verification attempt 1 (test-assertion string mismatch only; no real data; preserved under attempt1-failed receipt/report and private attempt record) and its rerun PASS; all other jobs succeeded. Max concurrent A6000 GPU was 1 (P6-C GPU jobs submitted sequentially; CPU jobs used no GPU). Zero downloads/new checkpoints/neural training/fine-tuning/shared-env edits/ACM MM modifications. Report-build and closeout verification (fresh tests and public-safety/consistency checks) append their own small single-core events after this table is generated; final authoritative cumulative totals including those events are recorded in `P6C_FINAL_EXECUTION_RECEIPT.json`.
