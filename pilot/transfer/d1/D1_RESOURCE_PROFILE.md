# D1 Resource Profile and Execution Plan

Status: D1-A in progress; no scientific neural/U1 job launched before the D1-A
fidelity gate passes.

## Approved environment and isolation

- Worktree: `.work/t0-transfer` (`codex/t0-transfer`, PR #3 draft).
- Private namespace: `.work/runs/d1-supervised-diagnosis/` (all D1 caches,
  checkpoints, logs, partial/final results).
- Python: lexical `.work/env/neurobolt-replication/bin/python` (verified
  Python 3.11.5, PyTorch/CUDA build in project venv); environment sourced via
  `.work/env/local.sh`. Shared environments are not modified.
- Cluster account/QOS: `neurogroup_acc`; GPU partition `batch_gpu` with
  explicit GRES `gpu:nvidia_rtx_a6000:1`. The account QOS permits at most two
  simultaneous A6000 GPU jobs; L40S is disallowed by QOS. No bypass attempted.
- CPU/GPU resources remain within user authorization; use the smallest request
  that fits each stage and track actual accounting.

## Completed D1 preparation resource use

| Job | Purpose | Allocation | Elapsed | Peak RSS | Outcome |
|---|---|---|---:|---:|---|
| 15401349 | token extraction (failed path shadowing) | 8 CPU, 32G, 1 A6000 | 12 s | ~0.9 GiB | FAILED technical; repaired |
| 15401351 | token extraction (cancelled after fix) | 8 CPU, 32G, 1 A6000 | 23 s | ~1.5 GiB | CANCELLED technical |
| 15401353 | token extraction: pretrained, random12345, random23456, 15 scans each | 8 CPU, 32G, 1 A6000 | 3 min 17 s | ~5.1 GiB | COMPLETED |
| 15401365 | first full GPU fidelity (CbraMod device-indexing failure) | 8 CPU, 32G, 1 A6000 | 46 s | ~2.9 GiB | FAILED technical; repaired |
| 15401374 | second GPU fidelity (U1 scheduler-truncation failure) | 8 CPU, 32G, 1 A6000 | 48 s | ~2.8 GiB | FAILED technical; repaired |
| 15401380 | fixed full GPU fidelity | 8 CPU, 32G, 1 A6000, 1 h | pending at report writing | - | pending queue |

CPU classical B0/B1/B2 fitting and waveform cache construction used the same
project venv inline (seconds to minutes; see private logs). No GPU feature
extraction or scientific model training occurred before the fidelity gate.

## Empirical timing anchors from verified work

- Waveform cache: 15 scans, support 7,515 windows (501 frames × 15), built
  locally from frozen filters; CPU only.
- Token extraction (job 15401353): 15 scans × 3 models in 197 s total on one
  A6000, batch 32; token cache shape `(15, 501, 26, 16, 200)` per model.
- CBraMod fidelity short training: two epochs on one 501-window scan
  (8 steps/epoch, 16 updates) took C3 4.15 s and C4 4.06 s (≈0.25 s/step) on
  one A6000; C1/C2 head-only took 0.216 s / 0.040 s for the same 16 updates.
- Historical D0 audit anchors: 4-participant CBraMod 50 epochs in 323 s;
  4-participant UnEBOLT 20 epochs in 313 s on a GPU. These are partial-cohort
  anchors, not D1 scientific results.

## Planned D1-B compute and launch policy

1. After D1-A pass, launch the two full-backbone arms **C3** and **C4**
   simultaneously on two A6000 GPUs (one job each) using
   `pilot/transfer/d1/run_neural_arm.sbatch <ARM>` (8 CPU, 48G, 24 h cap).
   Expected selection work per arm: 4 outer folds × 3 inner folds × 2 recipes ×
   50 epochs (at ~55 steps/epoch) ≈ 66k optimizer steps, estimated ~5–6 h with
   inner validation; outer refits add ~0.5–1 h. Job arrays are not required.
2. Run C1 and C2 (frozen native-token linear heads) after/alongside as GPU
   resources allow; expected seconds per step and substantially faster than
   full-backbone arms. Both follow identical recipes per arm.
3. Run U1 official-source UnEBOLT (`run_u1.sbatch`: 8 CPU, 48G, 48 h cap,
   1 A6000) after/with available GPU slot; inner selection includes 4×3×2
   recipe runs with 20/30 epochs and official sampler; estimated ~3–5 h.
4. All scripts write private logs under
   `.work/runs/d1-supervised-diagnosis/logs/` and results under
   `.work/runs/d1-supervised-diagnosis/results/`. Do not touch unrelated jobs
   15399117 or 15400913.
5. Record actual job IDs, scheduler states, elapsed GPU/CPU-hours, peak RSS,
   caches/checkpoints sizes and failed allocations in the D1 execution report
   and verification report as jobs complete.

## Stop/rollback and failure handling

- Technical failure → systematic debugging, repair ledger entry, fresh
  verification; never interpret as a scientific negative result.
- Do not request more than two concurrent A6000 jobs or bypass QOS; wait or
  serialize if queue constrained.
- No new datasets, no development/locked-test access, no D2–D4 execution, no
  new architecture. All scientific results must be replayed from immutable
  prediction archives.
