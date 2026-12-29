# D1-A Implementation and Training-Fidelity Report

Status: **PASS** (D1-A readiness gate satisfied; D1-B scientific execution
conditionally authorized after this receipt).
Date: 2026-12-15 (cluster local time).
Scope: implementation, data, checkpoint and optimization-path fidelity on the
training partition only. These checks are **not** scientific generalization
results and do not by themselves support any efficacy claim.

## Evidence chain

- Readiness receipt: `pilot/transfer/d1/D1_READINESS_RECEIPT.json` binds code,
  configuration, dependency versions, official source revisions, checkpoint
  hashes, training-manifest hashes, cache-manifest hashes and fold definitions.
- Config: `pilot/transfer/d1/D1_CONFIG.json` (frozen before scientific runs).
- Repair history: `pilot/transfer/d1/D1_REPAIR_LEDGER.md` (R1–R12).
- Fidelity job: Slurm `15401380` (account `neurogroup_acc`, partition
  `batch_gpu`, 8 CPU, 32 GiB host RAM, 1× NVIDIA A6000, 1 h requested),
  completed `COMPLETED`, exit `0:0`, elapsed `00:01:08`, MaxRSS `2,780,652 KiB`,
  1 GPU-hour allocated, 0 CPU-hours beyond allocation accounting.
- Private outputs: `.work/runs/d1-supervised-diagnosis/fidelity/partial-*.json`.
- Regression suite: `pilot/transfer/d1/test_d1.py` → **9 passed in 1.733 s**;
  `py_compile` of all D1 Python modules passed.

## Fidelity check totals

| Group / device | Checks | Failed | Elapsed | Key role |
|---|---:|---:|---:|---|
| Data / CPU | 229 | 0 | 10.54 s | Split/target/cache/fold integrity |
| CBraMod / CPU | 14 | 0 | - | Architecture, masks, optimizer, reload (CPU) |
| CBraMod / CUDA | 15 | 0 | 18.61 s | Same plus GPU gradients, real-subset updates |
| U1 UnEBOLT / CPU | 7 | 0 | - | Channel order, checkpoint load, groups, reload |
| U1 UnEBOLT / CUDA | 8 | 0 | 29.00 s | Same plus real-subset official-engine updates |

No required check failed in job `15401380`. CPU partials contain only
GPU-deferred skips that were executed and passed by the CUDA job.

## Data and protocol integrity (229 checks)

- Exact training partition: **12 participants, 15 scans**; no development or
  locked-test IDs are present; access flags remain false for development and
  locked test in both the private training manifest and D1 caches.
- Four participant-grouped outer folds have disjoint fit/validation
  participants; validation participants do not overlap their fit participants.
- Deterministic three participant-grouped inner folds per outer fit set are
  disjoint and cover the fit set; no inner-validation participant leaks into
  inner training.
- Waveform cache: 15 scans × 501 support windows at frames **33–533 inclusive**
  (15 × 501 = 7,515 windows), 26 EEG channels, 200 Hz, centered 16 s (3,200
  samples); per-file SHA-256 matches the manifest; source context alignment and
  release-direct BOLD target identity verified (`567 × 64` target array).
- Token cache: three frozen CBraMod models (`pretrained`, `random12345`,
  `random23456`), 15 scans each, shape `(501, 26, 16, 200)` per scan; token
  files match manifest hashes; token values finite; token-to-waveform source
  binding verified; the three models produce distinct caches; checkpoint
  identity hash verified.
- No token standardization/normalization is applied (official pipeline does
  not include it). Cache-scale asymmetry is recorded as a limitation, not
  silently corrected.

## CBraMod C1–C4 fidelity (CPU + CUDA)

- Matched head across C1–C4 at the same seed: exact equality of initialized
  head weights; head is the official CBraMod downstream analogue
  (`proj_out = nn.Identity()`, flatten `26 × 16 × 200` tokens, one
  `nn.Linear(83200, 64)` head).
- Trainable masks: C1/C2 train head only (5,324,864 trainable parameters);
  C3/C4 train backbone + head (10,208,464 trainable parameters), with only the
  official non-trainable `backbone.patch_embedding.mask_encoding` tensor
  excluded from optimization. Matched AdamW backbone/head groups and base
  learning rates verified.
- Pretrained CBraMod checkpoint SHA-256
  `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`
  verified; 209 loaded tensors match checkpoint; C4 random backbone differs
  from the pretrained checkpoint.
- Forward output shape `(B, 64)` and finite outputs for all arms; per-step
  warmup+cosine schedule finite; checkpoint save/reload parity max abs diff
  `0.0` for C1/C3/C4.
- Synthetic known-mapping recovery through the actual C1 path reduced
  validation NMSE from `0.7736` to `0.3393` after 64 optimizer updates
  (head delta L2 `3.64`), confirming the readout path can learn a known
  mapping.
- Token-cache forward parity against fresh CBraMod forward: max abs diff
  `2.43e-4` (pretrained) and `7.78e-3` (random12345) — small relative to token
  scale but nonzero; attributable to cache/fresh forward numeric path and
  documented rather than hidden.
- Real training-scan subset produces finite gradients and finite parameter
  updates in all four arms; two-epoch real-subset fits (16 updates) update the
  intended head/backbone parameters; C1/C2/c3/c4 gradients finite. C3 and C4
  loss magnitudes differ sharply because random-initialized tokens have much
  larger scale (~60×) than pretrained tokens; no normalization was applied.
- CUDA device used for fidelity: `NVIDIA RTX A6000`.

## U1 official-source UnEBOLT fidelity (CPU + CUDA)

- Exact 26 VU EEG channel order and official `[CLS] + standard_1020` input
  channel mapping verified: `[0, 1, 3, 18, 22, 40, 44, 62, 66, 81, 83, 16, 24,
  38, 46, 60, 68, 2, 20, 42, 64, 75, 82, 26, 36, 48, 58]`.
- Official LaBraM checkpoint SHA-256
  `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c`
  verified; 219 initialized UnEBOLT tensors match the filtered official
  checkpoint; checkpoint load does not silently skip mismatched keys.
- Official optimizer: 28 layer-decay groups, layer-decay range `1.0` to
  `0.003697`, 427 trainable tensors out of 428 (only official
  `mss_module.index` buffer excluded); all trainable parameters covered.
- Joint-64 forward produces finite `(B, 64)` predictions; checkpoint
  save/reload parity max abs diff `0.0`.
- Real training-scan subset through the official `engine.py` path:
  **35 optimizer updates** over 5 epochs × 7 updating full batches/epoch
  (official floor(501/64) truncation; logged 8 batches/epoch but only first 7
  count as full updates), first train loss `1.0537`, final train loss
  `0.9935`, finite loss/gradients, parameter delta L2 `1.5258`, elapsed
  `24.35 s`; this is an in-sample optimization fidelity check, not a
  generalization result.

## Verified technical repairs summarized

R10 (CBraMod CUDA device indexing), U1 optimizer scheduler horizon assertion
(warmup 35 steps > truncated 14-step horizon), and U1 `mask_enc_1d_model`
identifier mismatch were diagnosed with systematic debugging, fixed, and
re-verified in job `15401380`. Full details and root causes are in
`D1_REPAIR_LEDGER.md`. No scientific outcome was used to tune any repair.

## Limitations at the gate

- C1 vs B1 changes both pooling and readout capacity; it is not a pure pooling
  contrast (also recorded in `D1_SOURCE_MAP.md`).
- C1/C2/C3/C4 share one head architecture and a small frozen recipe grid;
  pretrained vs random token scale asymmetry is unnormalized and may affect
  optimization; this is a prespecified comparison property, not a verified
  conclusion.
- Fidelity does not establish that 12-participant paired supervision is
  sufficient, nor that any model is scientifically effective.
- All checks used training-partition data only; development/locked-test remain
  untouched.

**Gate decision:** D1-A implementation/training fidelity PASS; one fresh
readiness receipt exists; proceed to D1-B under the frozen protocol without
changing methodology. Any subsequent code/config/checkpoint/data change
invalidates this receipt until re-verified.
