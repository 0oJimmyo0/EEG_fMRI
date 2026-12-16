# D1 Frozen Protocol — Supervised Training Capability and Cross-Modal Transfer

Status: **frozen before scientific execution** (2026-12-15). Any change to code,
configurations, folds, recipes, metrics, or data requires a new versioned
protocol and fresh readiness receipt. D1-A technical fidelity must pass before
D1-B scientific results are interpreted.

## 1. Scope and authorization

D1 follows accepted D0 Direction A (see `pilot/transfer/DIAGNOSIS_*`). It tests
whether moderate/negative EEG-to-BOLD results come from closed pretrained
representations, restricted native-token access, training recipes, or limited
paired supervision. Only the 12-participant/15-scan NeuroBOLT **training**
partition is used. Development and locked-test signal arrays are never read.
T1 and GCPRA remain retired; privileged-fMRI adaptation remains paused; ACM MM
is independent and untouched.

## 2. Fixed data contract

- Dataset revision: NeuroBOLT `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`.
- 12 training participants, 15 training scans.
- 26 EEG channels in the verified NeuroBOLT channel order; 200 Hz; 16 s
  (3200-sample) centered windows; TR 2.1 s; frames 33–533 inclusive
  (501 support frames per scan, 7,515 aligned training windows).
- Targets: release-direct DiFuMo-64 BOLD, 567 frames per scan, no new target
  filter, no retrospective held-out-target normalization.
- Input preprocessing for neural arms: 0.5 Hz high-pass, 0.15 Hz low-pass
  Butterworth (zero-phase, MNE official behavior), 200 Hz, 26-channel
  NeuroBOLT order, per-window unit scaling `x / 100` (official UnEBOLT/CBraMod
  training convention), identical to the frozen D1 waveform cache. No
  per-window or per-scan z-scoring is added.
- Classical arms B0/B1/B2 use the existing verified T1 feature arrays and
  target/support definitions through `pilot/transfer/t1/data.py`; they are
  refit under the D1 folds and inner selection rather than copied from T1.
- Frozen outer folds: the existing four participant-grouped folds from the
  verified training manifest (`FOLD_SEED=42`), 15 scans total; each outer fit
  participant set has 9 participants. Fold composition is stored only in the
  private manifest.
- Inner selection: deterministic three-fold participant-grouped split within
  each outer fit set (three held-out participants per inner validation fold;
  `INNER_SEED=1042`), identical across every arm and seed. This replaces T1's
  nine inner leave-one-participant-out splits for neural feasibility; the
  documented deviation is frozen before any D1 scientific outcome is seen.
- All selection (feature alpha, gamma, epoch, recipe) uses inner-training and
  inner-validation data only. Outer validation scans influence no selection.

## 3. Model arms

| ID | Readout / training | Purpose |
|---|---|---|
| B0 | Band power (520) + Ridge | Strong conventional reference |
| B1 | Frozen pooled pretrained CBraMod (800) + Ridge | Historical FM reference |
| B2 | Frozen pooled random CBraMod (800) + Ridge | Frozen pretraining control |
| U1 | Official-source UnEBOLT joint-64 supervised (full official UnEBOLT model initialized from the pinned LaBraM checkpoint, all released trainable parameters, released optimizer/loss/sampler) | Task-specific supervised reference |
| C1 | Frozen pretrained CBraMod native tokens (26×16×200=83,200) + trainable linear head | Representation accessibility |
| C2 | Frozen random CBraMod native tokens + identical head | Matched pretraining control |
| C3 | Pretrained CBraMod full fine-tuning + matched linear head | Task-specific adaptation |
| C4 | Random CBraMod full supervised training + matched linear head | Architecture-matched scratch control |

Notes:
- C1/C2 share the exact head (`nn.Linear(83200, 64)`), initialization seed
  rule, optimizer/schedule candidates, and folds. C3/C4 share the exact
  backbone architecture and head, optimizer-group structure, and recipes.
- Seed semantics: inner selection for C1–C4 uses seed `12345` (for C2 this
  uses the frozen random-initialized CBraMod token cache `random12345`).
  Outer refits use seeds `12345` and `23456`; C1 always uses the same
  pretrained token cache while C2 uses `random12345` for outer seed `12345`
  and the independent matched initialization `random23456` for outer seed
  `23456`. C3 loads the same pretrained checkpoint for both seeds; C4
  initializes its random backbone with the outer seed. Head initialization and
  training order follow the outer seed for both paired arms. This seed
  policy was fixed before scientific outcomes and will be reported for every
  arm, including per-seed results.
- C3 loads the pinned official CBraMod checkpoint
  (`pretrained_weights.pth`, SHA-256 verified) and replaces only `proj_out`
  with `nn.Identity`, matching the official downstream convention. C4 initializes
  the same architecture from scratch with matched seed policy. Head weights are
  initialized identically for matched pair comparisons given the same seed.
- Token standardization is NOT applied; pretrained and random tokens have
  different scales (~60×), so the shared recipe grid includes a lower-LR
  conservative option available equally to all arms.
- B1 versus C1 changes both pooling and readout capacity; it does **not**
  isolate pooling. Interpret C1−B1 accordingly.

## 4. Prespecified hyperparameter candidate sets and selection

Classical Ridge/Banded Ridge candidates use T1's verified definitions:
11 normalized alpha candidates `logspace(-7, 3, 11)` and 64 deterministic
banded-Ridge gamma candidates when applicable.

Neural recipes (fixed before scientific fits):

- `CB-R1` (official CBraMod multi_lr + per-update cosine, no warmup):
  backbone lr `1e-4`, head lr `5e-4`, weight decay `0.05`, 50 epochs,
  warmup `0`, clip `1.0`, eta_min `1e-6`, batch 64.
- `CB-R2` (conservative regularized/lower-head-LR variant, linear warmup):
  backbone lr `3e-5`, head lr `2e-5`, weight decay `0.10`, 50 epochs,
  warmup 3 epochs, clip `1.0`, eta_min `1e-6`, batch 64.
- `HEAD-R1`: head lr `5e-4`, weight decay `0.05`, 50 epochs, no warmup,
  clip `1.0`, eta_min `1e-6`, batch 64.
- `HEAD-R2`: head lr `2e-5`, weight decay `0.10`, 50 epochs, warmup 3 epochs,
  clip `1.0`, eta_min `1e-6`, batch 64.
- `U1-R1`: official UnEBOLT defaults — lr `3e-4`, min_lr `1e-6`, weight decay
  `0.05`, warmup 5 epochs, layer decay `0.65`, 20 epochs, batch 64, loss
  weights MSE `0.8` / temporal `0.1` / ROI `0.1`, dropout `0.1`, drop-path `0.1`.
- `U1-R2`: same official recipe with 30 epochs (undertraining diagnostic).

For C1–C4: per outer fold, every candidate recipe is trained with selection
seed `12345` on the three inner folds; the recipe/epoch with the lowest mean
inner-validation participant-macro normalized MSE is selected for that outer
fold. The LR schedule horizon remains the recipe epoch horizon on outer refit
truncated at the selected epoch, so outer trajectories match inner curves.
For U1: official engine/optimizer/sampler; inner selection chooses the
official recipe (20 vs 30 epochs) and epoch by the same inner metric; outer
refit truncates epochs at the selected epoch while retaining the official
schedule horizon. Outer refits run for seeds `12345` and `23456`. All seeds
and all results are reported.

## 5. Training fidelity requirements (D1-A)

Before scientific execution, the fidelity gate verifies: data unit/channel/
alignment/ROI/token dimensions; actual checkpoint identity; trainable masks;
optimizer groups and update counts; finite gradients/parameter updates;
known-mapping synthetic recovery; small real-subset fitting; checkpoint
save/reload parity; independent metric recomputation; fold/leakage safety;
and residual timing controls. Failed technical checks are repaired and
re-verified, never interpreted as scientific negative results.

## 6. Metrics and primary comparisons

Primary endpoint: **participant-macro, ROI-macro, outer-training-normalized
MSE** (T1 definitions, computed on frames 33–533 inclusive and the 64 ROIs,
with training-split target mean/variance normalization).
Secondary: Pearson correlation, raw MSE/RMSE, both defined R² metrics,
prediction/target variance, calibration slope, bias, participant/ROI
variability, residual spectra, timing-shift controls, trainable parameters,
and resource cost.

Prespecified comparisons: primary C3 vs C4; practical C3 vs B0; also B1 vs B2,
C1 vs C2, C1 vs B1, C3 vs C1, C4 vs C2, U1 vs B0.

Relative improvement `G = (reference NMSE − candidate NMSE) / reference NMSE`.
Strong positive screening requires `G >= 0.02` (2% relative improvement) and
improvement in at least 9/12 participants, applied separately to the main
comparisons. All prespecified outcomes, including negatives, are preserved.
Small-cohort/cross-validation dependence caveats apply; do not claim a
universal scaling law or population-level random-initialization behavior.

## 7. Stop and decision rules

D1-A failed check → systematic debugging/repair, not scientific interpretation.
Strong train fit but weak validation → investigate overfitting/subject shift.
Native-token improvement → further representation-accessibility investigation.
Scratch and pretrained improve similarly → architecture/readout benefit rather
than pretraining benefit. Pretrained adaptation beats scratch and B0 → supports
subsequent paired-data scaling. All properly trained models weak → stronger
evidence for data scarcity/representation limitation/task observability. D2
only if concrete bounded optimization evidence justifies it.

No D2–D4 execution, no new datasets, no development/test access, no new
architecture, and no automatic revival of retired T1/GCPRA directions.
