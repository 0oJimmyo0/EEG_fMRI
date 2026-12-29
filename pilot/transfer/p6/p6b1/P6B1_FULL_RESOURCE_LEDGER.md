# P6-B1 — Full Resource Ledger

Created `2026-12-20T18:02:40Z`. Cumulative caps include all prior Tasks 0–2 smoke usage, all failed/superseded smoke attempts, full extraction, representative pilot verification, full matrix fitting, scoring, independent replay and closeout verification. Caps: CPU ≤24 allocated core-hours; A6000 GPU ≤6 GPU-hours (max one concurrent, ≤30 min/GPU job); peak private storage ≤40,000,000,000 B; zero downloads/new checkpoints/neural training/shared-env edits.

## Smoke baseline (from private smoke resource ledger, preserved outside Git)

- Smoke recorded events: 12 events, CPU `0.232615` core-h, A6000 GPU `0.096621` GPU-h; private smoke storage at baseline `125,149,372` B. The public smoke gate receipt snapshot recorded ≈0.2207 CPU-h before the final post-receipt verifier events; the full ledger uses the latest preserved private smoke ledger above, so no usage is omitted.

## Full-run events (all included in cumulative totals)

| Phase | Job | Wall seconds | Allocated CPU core-hours | Allocated GPU hours | Success |
|---|---|---|---|---|---|
| full_extraction | f1f2 | 266.954 | 0.074154 | 0.074154 | True |
| full_extraction | m1 | 248.066 | 0.068907 | 0.068907 | True |
| full_extraction | conventional | 598.159 | 0.166155 | 0.000000 | True |
| full_extraction | m2 | 164.890 | 0.045803 | 0.045803 | True |
| full_cache_verification | full_cache_verify | 31.000 | 0.008611 | 0.000000 | True |
| full_pilot_verification | full_pilot_verify | 357.611 | 0.099336 | 0.000000 | True |
| full_matrix_production | full_run_w12 | 2208.276 | 7.360919 | 0.000000 | True |
| full_scoring_failed_attempt1 | full_score_attempt1_failed | 58.000 | 0.016111 | 0.000000 | False |
| full_scoring | full_score | 368.792 | 0.102442 | 0.000000 | True |
| full_independent_replay | full_replay_w12 | 2401.773 | 8.005909 | 0.000000 | True |

- Full-only CPU `15.948348` core-h; full-only GPU `0.188864` GPU-h.
- **Cumulative incl smoke:** CPU `16.180964` / 24 core-h (headroom `7.819036`); A6000 GPU `0.285485` / 6 GPU-h (headroom `5.714515`).
- Private full namespace storage now `20,014,858,896` B; plus preserved smoke namespace `125,149,372` B; total preserved private storage approximately `20,140,008,268` B ≤ 40,000,000,000 B cap (headroom ≈19,859,991,732 B).
- Closeout verification (fresh tests and public-safety/artifact consistency checks) is appended to the private resource ledger after this report is generated; the final cumulative CPU/GPU/storage totals including that tiny single-core closeout event are authoritative in `P6B1_FULL_EXECUTION_RECEIPT.json`.
- Max concurrent A6000 GPU was 1 (GPU extraction jobs f1f2 → m1 → m2 submitted sequentially; each ≤30 min; CPU jobs used no GPU). Zero downloads/new checkpoints/neural training/shared-env edits/ACM MM modifications. Failed/superseded smoke attempts and all verification/jobs counted; no job exceeded caps.

