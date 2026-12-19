# D1 Training-Recipe and Supervised-Baseline Audit

Status: grounded in D0 audit + pinned source inspection (2026-12-15).
This document does not modify retired T1/GCPRA or paused privileged-fMRI work.

## 1. Historical status recovered

- The **full-12-participant, joint-64 supervised reference gate was never
  completed**. Historical full-12 work was scalar Thalamus only and therefore
  is not a joint-64 reference.
- Historical UnEBOLT/CBraMod/LaBraM/NeuroBOLT pilots used shortened smoke-test
  budgets, inconsistent target conventions/calibration sizes or incomplete
  training. Negative outcomes from those pilots are **not** evidence that the
  official model or hypothesis failed.
- T1 used frozen pooled features only; it did not test native-token readouts
  or task-specific backbone adaptation under a matched supervised protocol.
- D1 therefore implements U1 (official-source UnEBOLT joint-64) and matched
  CBraMod C1–C4 from scratch/pretrained under one frozen data contract.

## 2. Official source anchors

### UnEBOLT (commit `09a382897b85820854ddd4e47a1f851fa43d32d9`)

- Model: official `UnEBOLT` wrapper with 26 EEG channels, 64 ROIs; initialized
  from pinned generic LaBraM base checkpoint (all backbone keys verified,
  mismatched head/relative-position buffers intentionally removed by official
  `initialize_encoder`).
- Training mode: intersubject, batch 64, cyclic sequential sampler over scans,
  AdamW with layer-wise decay 0.65, lr 3e-4, min_lr 1e-6, weight_decay 0.05,
  warmup 5 epochs, cosine schedule, 20 epochs (official default; 30 epochs as
  prespecified under-training diagnostic `U1-R2`), composite loss
  `CustomMSECorrLoss` weights MSE 0.8 / temporal 0.1 / ROI 0.1, dropout 0.1,
  drop_path 0.1, gradient clip 1.0.
- Input convention: raw EEG `/100`, shape `(B,26,3200)` rearranged to
  `(B,26,16,200)` per official engine.
- D1 deviations: support restricted to frames 33–533 (501 windows/scan), fixed
  deterministic support loader replacing random cyclic offset, and outer refit
  truncation at inner-selected epoch while preserving recipe LR horizon.
  Effective updates/epoch follow official `floor(n/64)` truncation.
- Verified: checkpoint hash, 219 loaded backbone tensors equal filtered
  checkpoint, 427 trainable parameter tensors (only `mss_module.index` frozen),
  28 layer-decay optimizer groups, finite `(B,64)` forward.

### CBraMod (commit `b9e961003214326972c567eff390e75b0287e32a`)

- Model: official `CBraMod` encoder; checkpoint SHA-256
  `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`;
  `proj_out` replaced by `nn.Identity()` for native token readout, matching
  official downstream code (`models/model_for_*.py`).
- Downstream head: official `all_patch_reps_onelayer` pattern is flatten all
  patch representations followed by one linear layer; D1 uses
  `nn.Linear(26*16*200=83200, 64)` for joint-64 regression, matched across
  C1–C4 and initialized identically for a given seed.
- Official downstream optimizer reference: AdamW backbone/head parameter
  groups, base head lr `0.001*(batch_size/256)**0.5` ≈ `5e-4` at batch 64,
  weight decay 0.05, cosine to 1e-6, gradient clip 1.0. D1 CB-R1 uses
  backbone lr 1e-4/head 5e-4; CB-R2 is prespecified lower-LR/warmup variant
  (backbone 3e-5/head 2e-5/wd 0.10/warmup 3 epochs). All candidates are
  evaluated for both pretrained and scratch arms with identical selection
  protocol.
- D1 token scale observation: frozen pretrained tokens have ~60× larger scale
  than random-init tokens (std ~0.08 vs ~5), so CB-R2 provides a fair
  lower-LR option; no normalization is applied (not official).
- Verified: loaded pretrained tensors equal checkpoint for C3; C4 random
  differs; C1/C2 train head only; C3/C4 train backbone+head; matched head
  initialization/forward/reload parity pass.

### Classical references B0/B1/B2

- Reuse verified T1 feature arrays and T1 `fit_single_ridge`,
  `training_scale`, `scan_metrics`, `participant_macro` definitions.
- Refit under D1 outer folds and deterministic three-fold inner selection
  (normalized alphas logspace(-7,3,11)); not copied from historical results.
- B0 band power (520), B1 frozen pooled pretrained CBraMod (800), B2 frozen
  pooled random CBraMod (800). They provide matched practical baselines for
  C3 vs B0 and B1 vs B2.

## 3. Training fidelity gate status

The D1-A gate verifies data alignment/hash, preprocessing parity, checkpoint
identity, trainable masks, optimizer groups, finite gradients/parameter
updates, known-mapping synthetic recovery, small real-subset fitting,
checkpoint save/reload parity, independent metric replay, leakage prevention,
and residual timing controls. Full GPU fidelity job 15401365 was submitted on
`batch_gpu` A6000 after CPU partials passed; results are recorded in
`D1_FIDELITY_REPORT.md`. Scientific C1–C4/U1 fits must not start until the gate
passes.

## 4. Compute strategy note

ACCRE QOS `neurogroup_account_batch_gpu` permits at most **2 NVIDIA A6000
GPUs account-wide** (`GrpTRES=gres/gpu:nvidia_rtx_a6000=2`); L40S requests are
rejected by QOS. D1-B will therefore use at most two concurrent GPU jobs,
with resume-safe per-arm/per-fold archives and no unnecessary arbitrary
CPU-hour cap.
