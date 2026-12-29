# P6-D — Task-0 Feasibility and Resource Ledger

Status: **BLOCKED before real-data execution — `P6D_BLOCKED_FEASIBILITY_BEFORE_REAL_DATA_EXECUTION`.** Created `2026-12-20T22:56:29Z`. No P6-D pre-access freeze, real extraction, target decoding, fitting, scoring or intervention execution occurred; all recorded usage is synthetic profiling/auditing only. Cumulative P6-D caps: CPU ≤12 allocated core-hours; A6000 GPU ≤1 GPU-hour; peak new P6-D private storage ≤10,000,000,000 B; zero downloads/checkpoints/neural training/shared-env/ACM MM edits; max one concurrent GPU; all attempts counted.

## Recorded P6-D resource events

| Phase | Job | Slurm job id | Wall seconds | Allocated CPU core-hours | Allocated GPU hours | Success |
|---|---|---|---|---|---|---|
| p6d_task0_synthetic_ubm_forward_profile | p6d_ubm_profile_batch8 | 15459784 | 46.000 | 0.012778 | 0.012778 | True |
| p6d_task0_synthetic_ubm_forward_profile | p6d_ubm_profile_batch_grid | 15459788 | 57.000 | 0.015833 | 0.015833 | True |
| p6d_task0_synthetic_official_processor_audit | p6d_ubm_processor_synthetic_audit | None | 12.000 | 0.003333 | 0.000000 | True |
| p6d_task0_interactive_scope_audit_conservative | p6d_task0_interactive_audit | None | 60.000 | 0.016667 | 0.000000 | True |

- Recorded events: 4; cumulative allocated CPU `0.048611` / 12 core-h (headroom `11.951389`); cumulative A6000 GPU `0.028611` / 1 GPU-h (headroom `0.971389`); current private P6-D root storage `12,217` B / 10,000,000,000 B (files 7); all caps within bounds.

- **Failed/cancelled attempts:** none failed/cancelled; both synthetic GPU profile jobs and synthetic CPU official-Processor audit succeeded and are fully counted. The private P6-D namespace contains only task-local logs/metadata/synthetic profiling outputs; no raw data, targets, predictions, checkpoints or private hashes are committed to Git.

- **Projected literal-methodology requirement (blocker):** UBM alternative per-allocation extraction requires 568,080 support frames / 1,136,160 half-window encodes; official A6000 synthetic throughput 136.2–143.1 frames/s gives forward-only 66.2–69.5 min (1.10–1.16 GPU-hours) before model load/preprocessing/scaler/IO, exceeding the authorized 1 GPU-hour cap; per-allocation feature storage for independent replay would be 3,490,283,520 B vs frozen planning line 46,172,160 B. No execution attempted beyond synthetic profiling.

- **Stop condition satisfied:** feasibility gate failed before real-data access; no cap was exceeded; no methodology was silently changed. Await explicit researcher decision on protocol clarification/reduced scope and/or increased GPU/storage caps; P7 remains NOT AUTHORIZED.
