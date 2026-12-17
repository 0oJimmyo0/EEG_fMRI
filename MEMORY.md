# MEMORY.md — EEG-fMRI Transfer Track (`codex/t0-transfer`)

## 1. Current Objective & Status

- **Active Branch / Worktree:** `codex/t0-transfer` at
  `.work/t0-transfer/` (draft PR #3). `main` intentionally untouched. P1
  closeout commit: `e01a058` (on top of `40b72e6`).
- **Completed P1 Pilot (2026-12-17):** Publication-Oriented
  Paired-Supervision Allocation Pilot **COMPLETE & VERIFIED**. All 288 CPU
  configurations executed on existing verified training-role caches; 288
  immutable private prediction archives under
  `.work/runs/p1-paired-allocation/`; independent replay PASS; public-safe
  artifacts under `pilot/transfer/p1/`.
- **P1 Scientific Decision:** practical pilot screen **PASS** at primary
  budget B=1440 (`I = -0.024388`, 10/12 participants directionally consistent
  negative, all 3 draws negative) and supporting B=720 (`I = -0.035036`,
  10/12 negative; 1/3 draws positive). Direction: increasing participant
  diversity from N=3 to N=9 at fixed total supervision reduced NMSE more for
  band-power Ridge than frozen pooled pretrained-CBraMod Ridge.
- **D1 Historical State:** D1 artifacts remain exploratory with audit caveats
  documented in `pilot/transfer/p1/P1_NOVELTY_AND_HISTORICAL_AUDIT.md`
  (preprocessing wording drift, token-scale asymmetry, flattened native head,
  no runtime readiness enforcement, incomplete neural replay/decision). D1
  results are not used as P1 baseline. D1-B queue status is separate/historical;
  no D1 artifacts were modified during P1.
- **Authorization Boundary:** D2–D4, new feature extraction, new cohorts,
  development/locked-test access, and locked evaluation are **not
  authorized**. P1 makes no universal scaling-law, observability-ceiling, or
  publication-readiness claim.

## 2. P1 Key Results & Verification

- **Frozen design:** 12 training participants, 15 scans, 4 participant-grouped
  outer folds (9/3 split), 3 prespecified draws, budgets B=720/1440, N=3/6/9,
  frames/person 240/120/80 (B=720) and 480/240/160 (B=1440), support frames
  33–533 inclusive (501), release-direct DiFuMo-64 targets, common
  outer-training reference variance primary NMSE, budget-local NMSE reported
  separately, no participant-self normalization.
- **Families:** `band_power` Ridge (520-d), `pretrained_cbramod` pooled Ridge
  (800-d), `random_cbramod` pooled Ridge (800-d), `pretrained_labram` pooled
  Ridge (800-d). Only one verified pooled random seed (`random12345`);
  pooled `random23456` unavailable/not regenerated.
- **All-condition primary common NMSE range:** 0.9167–0.9909. N=9 vs N=3
  absolute deltas negative for all families/budgets; B=1440 vs B=720 effect
  negative for all 12 family/N combinations (-0.0087 to -0.0242).
- **Secondary:** pretrained-vs-random CBraMod interaction positive
  (+0.0069 B=1440, +0.0227 B=720) but failed pilot screen consistency;
  LaBraM interaction vs band power negative (-0.0216, -0.0422), 8/12
  consistent, screen not met.
- **Pre-execution gates:** 9/9 unit/synthetic tests, compile-all, 72 allocation
  contract checks, 288 nested segment checks, representative synthetic profile
  (3.50 s wall, 13.18 s CPU, 442 MB RSS), independent replay self-test PASS.
- **Execution:** original matrix 557.3 s wall / 2051.9 s CPU, 127.89 MB
  archives, peak RSS 442,276 KB; independent replay 288/288 PASS in 314.36 s
  (max metric diff 1.57e-7, max alpha-curve diff 1.04e-12).
- **Readiness/execution receipts:** `pilot/transfer/p1/P1_READINESS_RECEIPT.json`
  (`PASS`, fresh binding verified via
  `matrix_runner.py --verify-receipt-only`); private execution receipt under
  `.work/runs/p1-paired-allocation/execution_receipt.json`.

## 3. P1 Artifacts

Public (`pilot/transfer/p1/`): `p1_config.py`, `p1_common.py`, `sampling.py`,
`fitting.py`, `matrix_runner.py`, `verify_gates.py`, `test_p1.py`, `replay.py`,
`aggregate.py`, `P1_CONFIG.json`, `P1_FROZEN_PROTOCOL.md`, `P1_SOURCE_MAP.md`,
`P1_NOVELTY_AND_HISTORICAL_AUDIT.md`, `P1_READINESS_RECEIPT.json`,
`P1_REPLAY_REPORT.json`, `P1_RESULTS.json`, `P1_RESULTS.md`,
`P1_SCIENTIFIC_DECISION.md`, `P1_VERIFICATION_REPORT.md`,
`P1_REPAIR_LEDGER.md`.

Private (not committed): `.work/runs/p1-paired-allocation/` containing
`predictions/*.npz` (288 mode-0400 archives), `results_private/*.json`,
`analysis/replay.json`, `analysis/aggregate_private.json`, `logs/`, and
`execution_receipt.json`.

## 4. Constraints & Next Action

- Keep verified interpreter lexical path
  `.work/env/neurobolt-replication/bin/python`; do not realpath it.
- Preserve PR #3 as draft; no force-push/merge; keep participant/scan IDs,
  private manifests, raw arrays/predictions, checkpoints and credentials out
  of commits. Advanced D1/E/F and P1 follow-up work require new authorization.
- **Next action:** researcher review of P1 verified results/decision; no
  automatic launch of D2–D4, new feature extraction, or locked evaluation.
