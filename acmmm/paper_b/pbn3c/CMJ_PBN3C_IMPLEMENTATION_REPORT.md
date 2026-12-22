# PB-N3C — Temporal Backbone

**Status:** `VERIFIED`  
**Scope:** PyTorch float32 task-specific temporal backbone (not an exact official reproduction) trained on frozen WEAR development groups; seeds 2027/2028/2029; rotations 0–3; 12 final checkpoints. No sbj_0/test feature access.

## Implemented protocol

- Separate `Linear(600,128)+ReLU+LayerNorm` inertial and `Linear(2048,128)+ReLU+LayerNorm` visual projections; unobserved visual embedding exactly zero without reading masked visual payloads.
- GRU input `[inertial embedding 128, authorized visual embedding 128, binary visual mask 1, capped age/10 1]` = 258; single-layer unidirectional GRU hidden 128; `Linear(128,19)` classifier including null class 0.
- Age: initial 10 before first read, cap 10, age input 0 on read row, else capped rows since read; pre-acquisition age = `min(prev_age_after_row+1,10)`.
- Feature standardization: per rotation coordinate-wise mean/std over backbone-training participants only, float64 accumulation, float32 application, std floor `1e-6`; cached privately (4 rotations × 17 participants, 4,382,182,016 B).
- Training: chronological non-overlapping 128-row chunks (final shorter chunk included), zero hidden at participant start, detached hidden carried between chunks, one AdamW update per chunk (lr 1e-3, wd 1e-4), gradient clip max-norm 1.0, ordinary 19-class CE, 20 epochs, final checkpoint, no tuning. Participants shuffled only between epochs; one masking regime sampled uniformly from 6 options (inertial-only, full, random-offset K=2,3,5,10) per participant per epoch using frozen PCG64 SeedSequence.
- Evaluation: same frozen predictor for inertial-only and full-visual schedules on evaluation group Gk, all rows retained at PB-N3C. Determinism via `torch.use_deterministic_algorithms(True)`, CUBLAS workspace fixed, TF32 disabled.

## Verification

- Unit tests **8/8 PASSED**: manual GRU float32 forward parity, unobserved visual zero/masking invariance with NaN corruption on masked rows, recurrence/chunk parity/reset, detached hidden, schedules/age/counts, normalization isolation/std floor, metrics/label isolation, gradient clipping/update, deterministic evaluation.
- Independent replay (no production imports) **7/7 checks `VERIFIED`**, failure_count 0: recomputed all 102 per-participant/schedule/seed metrics from private logits and independent labels (716+ comparisons, max error `2.22e-16`, 0 tolerance violations at 1e-10), manual GRU forward parity on real checkpoint rows max error `7.39e-6` within float32 atol/rtol 1e-5, checkpoint/meta hash consistency, public aggregate match, privacy and profile checks.
- Smoke/profile: 1 epoch (383 updates) wall 3.92 s on 1× A6000; projected 97,920 total updates and 0.362 projected GPU-hours with conservative overhead (cap 60 h; within limits). Full training/eval array completed 12/12 tasks; actual aggregate GPU/CPU accounting recorded in resource receipt.
- Public results: `CMJ_PBN3C_RESULTS.json` and `CMJ_PBN3C_RESULTS_TABLE.csv` contain aggregate/seed-level metrics only; no per-participant identifiable records, logits or weights in public Git. Private checkpoints/logits/labels remain in authorized private root.

## Artifacts under `acmmm/paper_b/pbn3c/`

`pbn3c_model.py`, `pbn3c_rollout.py`, `pbn3c_metrics.py`, `pbn3c_data.py`, `prepare_pbn3c_data.py`, `train_pbn3c.py`, `evaluate_pbn3c.py`, `aggregate_pbn3c.py`, `test_pbn3c.py`, `independent_replay_pbn3c.py`, `CMJ_PBN3C_NORMALIZATION_CACHE_RECEIPT.json`, `CMJ_PBN3C_PROFILE_RECEIPT.json`, `CMJ_PBN3C_RESULTS.json`, `CMJ_PBN3C_RESULTS_TABLE.csv`, `CMJ_PBN3C_UNIT_TESTS_RECEIPT.json`, `CMJ_PBN3C_INDEPENDENT_REPLAY_RECEIPT.json`, `CMJ_PBN3C_RESOURCE_ACCOUNTING.json`, `CMJ_PBN3C_VERIFICATION_RECEIPT.json`, this report.
