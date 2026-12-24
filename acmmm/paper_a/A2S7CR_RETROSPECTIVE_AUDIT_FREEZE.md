# A2-S7C-R Retrospective Methodological Audit — Frozen Criteria and Correction Procedure

**Status:** frozen before any new diagnostic outcome, refit, or corrected score was computed.
**Starting HEAD:** `8ffbab8f3a33915e1b3c80608d1529d0f79ec818` (`codex/acmmm-audit`, clean worktree, local = remote).
**Date (UTC):** 2026-12-24.
**Authority:** ACM MM Paper A A2-S7C-R only; stop after A2-S7C-R.

## 1. Scope and preservation

Audit and, where verified, correct D4 defects in historical A2-S6B and A2-S7C artifacts, plus the
retrospective scientific-validity audit (Task 3). Authorized resources: CPU <= 20 core-hours;
GPU <= 6 A6000 GPU-hours; max 2 concurrent GPUs; new storage <= 3 GiB; official reference transfer
<= 100 MB. No new supervised teacher training, datasets, backbone extraction, sealed/reserve
access, package installation, unrelated branches, ICME execution, or manuscript preparation.

Historical files in the repository and in the private stages `paper_a-a2s6b`, `paper_a-a2s7c`,
`paper_a-a2s7a` are read-only and never overwritten. A SHA-256 manifest of all historical public
artifacts is computed and receipted before correction; preservation is re-verified at closeout.
New outputs go to a new private stage `paper_a-a2s7cr` and new public-safe v2/erratum files only.

## 2. Pre-inspection hypotheses (stated before diagnostics)

- H1 (D4 coordinate mismatch): historical D4 inner-fold model selection and inner-fold training
  targets evaluate the frozen outer teacher on coordinates produced by inner-fold refit PCA
  rather than on the original outer-fold teacher coordinate system for the same raw
  observation/pair (`a2s6b_project.py`, `a2s7c_project.py`, `a2s7c_core.py`, `a2s6b_core.py`).
- H2 (CoMM inner-validation modality-2 provenance): `a2s7c_core.load_comm_seed_data` may map
  inner validation modality-2 features through the modality-1 PCA transform
  (`Z1_train_all` instead of `Z2_train_all`).
- H3 (other): any implementation defect discovered by source/artifact audit is classified
  without assuming the listed hypotheses are sufficient or correct.

## 3. Formal definitions

- **Source observation/pair identity:** for A2-S5 tasks, the raw feature row index in the frozen
  prepared dataset (`X1`, `X2`) for each `train_idx`/`val_idx` from the historical split manifest;
  for CoMM, the ordered pair `(i, j)` of source image indices from the historical fold pair pools
  (`fold_train_pairs`, `fold_val_pairs`, `outer_pairs`, `eval_pairs`) under the frozen seed schedule.
- **Outer teacher coordinate system:** per modality, the historical outer-fold preprocessing fit
  only on outer training source observations/pairs (`preprocess_outer` with `tr_idx` for A2-S5;
  `fit_pca_pair_features` with outer pair prefix for CoMM), including its exact fit-only centering,
  imputation, PCA basis/orientation/signs, and score standardization. Inner observations/pairs are
  mapped by applying that same outer transform to their source observations/pairs.
- **Historical teacher target (inner frame):** teacher forward logits evaluated on coordinates
  produced by independently refitting preprocessing on each inner-fold training split and applying
  it to inner train/validation observations (the suspected defect).
- **Corrected teacher target:** frozen outer teacher forward logits evaluated in the outer teacher
  coordinate system for the correctly indexed inner train/validation source observations/pairs.
- **Student-side preprocessing:** label-free preprocessing used as input to the additive D4
  student on the inner fold. Historical inner-PCA coordinates are retained for valid student
  inputs except where an identified implementation defect (H2) requires the inner-fold modality-2
  PCA basis for modality 2. Outer D4 refit student inputs remain the outer-fold coordinates.
- **Label-free D4 selection:** D4 reproduces only frozen teacher centered logits (MSE) and never
  uses class labels; the historical grid, splits, seeds, metric, early-stopping rule, capacity
  spec, initialization seeds, and refit rule are unchanged.

## 4. Task 1 freeze — audit gates and tamper controls

### 4.1 Coordinate-system parity gate (must pass before any corrected downstream scoring)

For both A2-S5 and CoMM pipelines and for both A2-S6B and A2-S7C:

1. Reconstruct outer and inner PCA transforms independently from source features (no production
   module import in the independent verifier) and compare with production transformed features
   and stored teacher outputs. Gate: max absolute feature/logit discrepancy <= 2e-5 (float32).
2. Recompute historical inner-frame teacher targets and corrected outer-frame teacher targets
   for all affected inner folds; quantify max/mean absolute logit difference, centered-logit
   difference, and argmax/flip statistics.
3. **Defect confirmation criterion:** H1 is confirmed if for any affected case the historical
   inner-frame and corrected outer-frame teacher target logits for the same source observation
   differ by max absolute > 1e-3, AND replaying the historical D4 selection rule on at least one
   representative A2-S5 case and one CoMM case reproduces stored historical selection metadata
   under inner-frame targets (selected lr/wd within 0, epochs exact, mean inner-validation MSE
   within 1e-5 relative/absolute) while outer-frame targets give a different target/selection.
4. **Parity gate:** the corrected selection pipeline must reproduce independent direct teacher
   outer-frame logits from source observations to max absolute <= 2e-5, with identical sample
   identities and centered-logit gauge. Corrected D4 models must match an independent refit of
   the selected configuration to <= 5e-3 max absolute logit (float32 nondeterminism tolerance)
   and every selected D4 model must be label-free.
5. **Tamper controls (all must be rejected by the parity/identity gate):**
   - observation/pair index permutation of the inner-to-outer mapping;
   - PCA score sign flip (each sign and combined) on the outer transform;
   - PCA basis rotation / column permutation of the outer transform;
   - sample-index swap between two inner observations;
   - coordinate-mismatch substitution (inner-frame target supplied where outer-frame is expected).
   A clean (unmodified) control must pass. A label-permutation invariance control must show D4
   selection/training targets and selected configuration are unchanged when labels are permuted,
   because D4 selection uses no labels.

### 4.2 Source citations

Official pinned references (no new transfer; local pinned sources hash-verified):
EMAP `b14bed3dbb4b2bba417fa4974f113506e596483c`; MultiBench
`49f9be224f342de005b7f001281f33df4301eb22`; CoMM
`f1fc87f889892ac6d61ee31659e0f1c46c249d58`. Implementation follows the frozen repository
configuration and these pinned sources; no production module may be imported by the independent
verifier.

## 5. Task 2 freeze — correction procedure

Only after Section 4 gates pass:

1. Recompute all affected D4 selections and outer refits using unchanged frozen teachers,
   historical grids, splits, seeds, budgets, early-stopping rules, estimands, and inference
   families:
   - A2-S6B: 4 A2-S5 tasks x dims {32, 8} x 5 outer folds x 4 full architectures
     (ADD, CONCAT, LRTF, MIF) x 3 initialization seeds = 480 cases.
   - A2-S7C: (4 A2-S5 tasks x 5 folds + 2 CoMM tasks x 10 generation seeds) = 40 instances
     x 7 architectures (U1, U2, ADD, CONCAT, RES, LRTF, MIF) x 3 initialization seeds = 840 cases.
2. Preserve unchanged teachers (weight/logit hashes), D1/D2/D3/FULL arrays, and their downstream
   results; verify exact hash preservation and D1/D2/D3 recomputation parity.
3. Recompute all D4-dependent downstream summaries with historical estimands and multiplicity
   families unchanged: A2-S6B D4 gap contrasts/statistics at d=32 and d=8; A2-S7C per-unit D4
   L, G, KL terms, D4 contrasts and classifications; A2-S7A D4 references from corrected A2-S6B
   D4 cases where applicable. Produce historical-versus-corrected aggregate tables and errata;
   never overwrite historical files.
4. Document explicitly: teacher exposure to outer training data (outer teacher and its PCA are
   fit on outer training observations including inner folds) and the conditional distillation
   estimand (teacher logits conditioned on the same observation's outer-frame representation).
5. Verify all non-D4 historical artifacts, receipts, hashes, and D1/D2/D3/supervised outputs are
   unchanged; record fresh resource accounting within the A2-S7C-R caps.

## 6. Task 3 freeze — scientific-validity audit criteria (descriptive, no outcome-driven thresholds)

All thresholds already frozen in historical configs are reused unchanged: practical margin
0.005 nats; families M=192 (L/U), M=96 (G), M=72 (D4 contrasts), stratified M=384; competitive
margin 0.0 nats; unstable range > 0.01 nats or selected best epoch >= 239. New thresholds are not
substituted after observing outcomes.

- **A. CoMM synergy qualification:** verify official label rule, pair alignment, class frequencies,
  split integrity, source-image identities, and PCA provenance against the pinned CoMM commit and
  frozen A2-S4 provenance. Compute training-only prevalence baselines and constant/majority
  predictors and from frozen outputs: NLL, balanced accuracy, AUROC, AUPRC, positive recall,
  predicted-positive rate, calibration intercept/slope. Report descriptive comparisons to
  training-prevalence constant baseline and classify learnable positive interaction utility as
  unsupported unless held-out frozen outputs show discrimination/calibration beyond the
  training-prevalence baseline within the frozen uncertainty; separate label defects, imbalance,
  and optimization/representation limitations. No threshold or label rule is redefined.
- **B. Architecture capacity:** reconstruct actual hidden widths, LRTF ranks/output dims, MIF
  output dims, fusion output dimensions, parameter counts, and centered-logit effective rank
  bounds from frozen configs/state dicts; compute empirical singular spectra/ranks of stored
  centered logits; quantify scalar/low-dimensional fusion bottlenecks for multiclass tasks;
  distinguish total parameter matching from functional capacity; verify RES zero-residual
  fallback and whether its residual MLP consumes both modality embeddings (unimodal components).
- **C. Teacher-quality strata:** reconstruct all training-instance and evaluation-unit counts;
  separate empty, insufficient, inconclusive, and supported cells; verify competitive/stable
  denominators and flag assignment from frozen selection records using frozen thresholds;
  examine whether inner-fold variation measures initialization instability or fold composition
  (compare within-unit inner-fold spread and outer initialization-seed variability
  descriptively). Do not redefine thresholds after outcomes.
- **D. Projection validity:** audit D1-D4 additive-preservation errors on ADD/U1/U2; separate
  linear approximation error from interaction removal; verify KL decomposition residuals, logit
  gauge centering, group weighting, multiplicity families, and practical-effect classifications;
  check every claimed positive utility and reversal result; audit statistical dependence and
  effective replication (groups vs folds vs seeds; seeds are not independent units). Recompute
  where D4 correction affects results.
- **Classification:** each finding is labelled `VERIFIED_CORRECT`, `IMPLEMENTATION_DEFECT`,
  `DESIGN_LIMITATION`, or `UNRESOLVED`. Claims are classified as surviving, weakened, requiring
  correction, or unsupported based on fresh verified evidence.

## 7. Deliverables

- `A2S7CR_IMPLEMENTATION_AUDIT.md`
- `A2S7CR_SCIENTIFIC_VALIDITY_REPORT.md`
- Versioned D4 correction/erratum (public-safe) and corrected aggregate tables
- Machine-readable verification, parity, tamper-control, preservation, and resource receipts
- Updated `MEMORY.md`, `AGENTS.md`, planning handoff/decision/progress records and storage ledger
