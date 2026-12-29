# P6-D-A — Full Resource Ledger

Created `2026-12-21T06:27:24Z`. All events include prior P6-D Task-0 profiling/synthetic usage, every P6-D-A setup/synthetic/smoke/extraction/fit/scoring/replay/report/verification attempt (including failures/cancellations). Revised caps: CPU ≤24 allocated core-hours; A6000 GPU ≤3 GPU-hours (max one concurrent GPU, each GPU job ≤30 min); peak new P6-D private storage ≤20,000,000,000 B; zero new downloads/checkpoints/source/dependency payload; zero neural training/fine-tuning; zero shared-environment edits; ACM MM isolated. **STOP after P6-D; P7 NOT AUTHORIZED.**

## Recorded P6-D/P6-D-A private resource events (all counted)

| Phase | Job | Slurm job id | Wall seconds | Allocated CPU core-hours | Allocated GPU hours | Success |
|---|---|---|---|---|---|---|
| p6d_task0_synthetic_ubm_forward_profile | p6d_ubm_profile_batch8 | 15459784 | 46.000 | 0.012778 | 0.012778 | True |
| p6d_task0_synthetic_ubm_forward_profile | p6d_ubm_profile_batch_grid | 15459788 | 57.000 | 0.015833 | 0.015833 | True |
| p6d_task0_synthetic_official_processor_audit | p6d_ubm_processor_synthetic_audit | None | 12.000 | 0.003333 | 0.000000 | True |
| p6d_task0_interactive_scope_audit_conservative | p6d_task0_interactive_audit | None | 60.000 | 0.016667 | 0.000000 | True |
| p6da_task0_synthetic_contract_verification | p6da_synthetic_verify | None | 9.364 | 0.002601 | 0.000000 | True |
| p6da_task0_preaccess_freeze | p6da_setup | None | 61.508 | 0.017085 | 0.000000 | True |
| p6da_ubm_filtered_base | p6da_ubm_preprocess | 15460590 | 152.737 | 0.042427 | 0.000000 | True |
| p6da_smoke_cpu_transductive | p6da_smoke_cpu | 15460591 | 250.446 | 0.069568 | 0.000000 | True |
| p6da_smoke_gpu_ubm_failed | p6da_smoke_gpu | 15460601 | 65.557 | 0.018210 | 0.018210 | False |
| p6da_task1_diagnostics_failed | p6da_task1_diagnostics | 15460589 | 374.969 | 0.104158 | 0.000000 | False |
| p6da_diag_ubm_baseline_parity_root_cause | p6da_diag_ubm_baseline | 15460606 | 52.738 | 0.014649 | 0.014649 | True |
| p6da_task1_diagnostics | p6da_task1_diagnostics | 15460610 | 546.010 | 0.151670 | 0.000000 | True |
| p6da_diag_ubm_float64_parity_root_cause_failed | p6da_diag_ubm_float64 | 15460617 | 10.000 | 0.002778 | 0.002778 | False |
| p6da_diag_windows64 | p6da_diag_windows64 | None | 12.330 | 0.003425 | 0.000000 | True |
| p6da_diag_f64capture | p6da_diag_f64capture | None | 12.075 | 0.003354 | 0.000000 | True |
| p6da_diag_xo_cross_process_determinism | p6da_diag_xo_save | None | 11.226 | 0.003118 | 0.000000 | True |
| p6da_diag_xo_cross_process_determinism | p6da_diag_xo_save | None | 11.138 | 0.003094 | 0.000000 | True |
| p6da_diag_ubm_cross_process_precision | p6da_diag_crossproc | 15460637 | 63.394 | 0.017610 | 0.017610 | True |
| p6da_ubm_filtered_base_failed | p6da_ubm_preprocess | 15460710 | 142.931 | 0.039703 | 0.000000 | False |
| p6da_ubm_filtered_base | p6da_ubm_preprocess | 15460714 | 96.423 | 0.026784 | 0.000000 | True |
| p6da_diag_ubm_cross_process_precision_2 | p6da_diag_crossproc2 | 15460764 | 28.692 | 0.007970 | 0.007970 | True |
| p6da_diag_shared_processor_input_parity | p6da_diag_shared_processor | None | 11.031 | 0.003064 | 0.000000 | True |
| p6da_diag_ubm_official_positions_parity_failed | p6da_diag_positions | 15460776 | 31.000 | 0.008611 | 0.008611 | False |
| p6da_diag_official_positions_cpu | p6da_diag_positions_cpu | None | 8.440 | 0.002344 | 0.000000 | True |
| p6da_diag_ubm_official_positions_parity | p6da_diag_positions | 15460795 | 27.885 | 0.007746 | 0.007746 | True |
| p6da_task1_diagnostics | p6da_task1_diagnostics | 15460790 | 530.691 | 0.147414 | 0.000000 | True |
| p6da_smoke_gpu_ubm | p6da_smoke_gpu | 15460895 | 36.062 | 0.010017 | 0.010017 | False |
| p6da_smoke_verification_report | p6da_smoke_verify | 15460914 | 0.436 | 0.000121 | 0.000000 | True |
| p6da_task1_independent_replay_failed | p6da_task1_independent_replay | 15460915 | 416.585 | 0.115718 | 0.000000 | False |
| p6da_task1_independent_replay | p6da_task1_independent_replay | 15461098 | 340.442 | 0.094567 | 0.000000 | True |
| p6da_transductive_fit_predict | p6da_transductive_w4 | 15461148 | 1008.712 | 1.120791 | 0.000000 | True |
| p6da_ubm_alternative_extraction | p6da_ubm_extract_u0 | 15461149 | 1252.274 | 0.347854 | 0.347854 | True |
| p6da_ubm_alternative_extraction | p6da_ubm_extract_u1 | 15461150 | 1286.102 | 0.357250 | 0.357250 | True |
| p6da_ubm_alternative_extraction | p6da_ubm_extract_u2 | 15461151 | 1274.106 | 0.353918 | 0.353918 | True |
| p6da_ubm_alternative_extraction | p6da_ubm_extract_u3 | 15461152 | 1114.232 | 0.309509 | 0.309509 | True |
| p6da_ubm_alternative_fit | p6da_ubm_fit_w4 | 15462148 | 132.234 | 0.146927 | 0.000000 | True |
| p6da_task2_intervention_scoring_failed | p6da_score_interventions | 15462149 | 229.000 | 0.063611 | 0.000000 | False |
| p6da_task2_intervention_scoring | p6da_score_interventions | 15462175 | 203.749 | 0.056597 | 0.000000 | True |
| p6da_independent_replay | p6da_replay_w4 | 15462369 | 1415.302 | 1.572558 | 0.000000 | True |
| p6da_reports_build | p6da_reports_build | 15462529 | 2.446 | 0.000679 | 0.000000 | True |
| p6da_closeout_verification_failed | p6da_closeout_verify | 15462537 | 232.696 | 0.064638 | 0.000000 | False |
| p6da_reports_build | p6da_reports_build | 15462557 | 2.090 | 0.000581 | 0.000000 | True |
| p6da_closeout_verification | p6da_closeout_verify | 15462558 | 195.563 | 0.054323 | 0.000000 | True |

- Recorded events: 43; cumulative allocated CPU `5.415656` / 24 core-h (headroom `18.584344`); cumulative A6000 GPU `1.484734` / 3 GPU-h (headroom `1.515266`); current private P6-D root storage `8,026,618,478` B / 20,000,000,000 B (headroom `11,973,381,522` B).

- Prior P6-D Task-0 synthetic/profile usage (CPU `0.048611` core-h, GPU `0.028611` GPU-h) is included. Failed/cancelled attempts and verification events are counted explicitly; report-build and closeout verification append their own single-core events after this table is generated; final authoritative totals are in `P6DA_FINAL_EXECUTION_RECEIPT.json`. Zero new downloads/checkpoints/neural training/shared-env edits/ACM MM modifications; maximum one concurrent A6000 GPU.
