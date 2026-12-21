# CMJ-0C3-H-P Readiness Report — Frozen Artifact Availability, Provenance and CPU-First Feasibility

**Stage:** CMJ-0C3-H-P — Intervention Headroom Qualification (preparation only)
**Status:** `READINESS_VERIFIED_PREPARATION_ONLY_AWAITING_RESEARCHER_APPROVAL`
**Base/expected HEAD:** `7e1695a31674bee5a7de76b2463a8543664cb9ea` (verified equal to remote at start)
**Scope:** Read-only availability/provenance inspection of already-frozen public and private CMJ-0B/0C2 artifacts; **no refitting, no new feature extraction, no validation rescoring, no validation labels loaded, no dev_test/sealed access, GPU 0, dataset acquisition 0**.

## 1. Public artifact preservation

- CMJ-0C3-P original draft and verification receipt are unchanged and preserved under `acmmm/paper_b/cmj0c3/`:
  - `CMJ_0C3_PROTOCOL_PROPOSAL.json` SHA-256 `90d3b8240068351facd9dce5e4e99d056931599d0491c2055e9c835c7147940f`
  - `CMJ_0C3_PREPARATION_VERIFICATION.json` SHA-256 `48c76807c7dfee552c66e685ae208126bc08d408899224a4cd977a6575ffa0db`
  - `CMJ_0C3_GAP_REPORT.md` SHA-256 `0e64dab127737fdb322a6ca57d0986fced2e0330c18b4b306f0f1e832df86a73`
  - `CMJ_0C3_HISTORICAL_AUDIT.json` SHA-256 `1676e9fa19a3e151028b77dc48bb84575243178d5b1d30ce6c476a655ffecc60`
- Frozen CMJ-0C2 public anchors remain unchanged:
  - `CMJ_0C2_PROTOCOL_FROZEN.json` SHA-256 `221dcadf609d029ada1347330f22ff2a832e694ed7d76b5111340886f1d4a8c8`
  - `CMJ_0C2_VALIDATION_RESULTS.json` SHA-256 `66fc294e7d4d2bf4033715563bab55da7def886e6e05509f5102d0d564c4bc35`
  - `CMJ_0C2_FINAL_REPORT.md` SHA-256 `bf092f205c5d4b26d00858c4b1a1cc84e297aeeb7d0cd4d4c9fa10f548b341be`
- Original CMJ-0C3-P draft, historical receipts and CMJ-0C2 frozen outcomes (**P PASS, R PASS, D PASS; L FAIL, E FAIL, S FAIL**) are not modified by this amendment/preparation.

## 2. Private artifact availability and provenance verification (read-only)

All private artifacts are outside Git in the existing authorized private roots. No private path is copied into public files. Hashes were verified against the frozen public receipts; summary (details in `CMJ_0C3H_PREPARATION_VERIFICATION.json`):

| Private artifact group | Availability | Provenance check |
|---|---|---|
| CMJ-0B source model checkpoints `source_seed2027.pt`, `source_seed2028.pt`, `source_seed2029.pt` | **3/3 present** | **3/3 SHA-256 match** frozen CMJ-0C2 protocol checkpoint hashes (`f52546cd...`, `72ee2b03...`, `84fac1c0...`); sizes 3,019,247 / 3,019,695 / 3,019,247 B |
| CMJ-0C2 fitted models and calibration (`fitted_models_and_calibration_hashes`) | **16/16 present** | **16/16 SHA-256 match** `CMJ_0C2_MODEL_FREEZE_RECEIPT.json`; includes `ridge_predictors.npz`, `source_means.npz`, `residual_calibration.npz`, `quality_calibration.npz` and saved model tensors |
| CMJ-0C2 private features (`private_feature_hashes`) | **12/12 present** | **12/12 SHA-256 match** model-freeze receipt: source/validation embeddings for 3 seeds, source/validation quality features, source supervised residual features |
| CMJ-0C2 frozen score outputs (`outputs`) | **6/6 present** | **6/6 SHA-256 match** `CMJ_0C2_SCORE_FREEZE_RECEIPT.json`: arm logits, detection ratios, supervised logits, probe logits, latent metrics, score metadata |
| CMJ-0C2 fit metadata hashes | **2/2 present** | **2/2 SHA-256 match** model-freeze receipt (`fit_predictors_metadata_v1.json`, `fit_supervised_detector_metadata_v1.json`) |
| Validation label files | **20/20 files present** (existence only; not opened/read in preparation) | Guarded access is through the frozen CMJ-0B `read_labels(..., split="validation", ...)` path; labels are read only by the post-score analyzer in execution |
| Existing metadata statuses | Present and consistent | Extraction `VERIFIED` (logit/gate parity 0.0, argmax mismatch 0, state immutable all seeds, labels not loaded, dev/sealed not accessed); quality `VERIFIED`; model freeze `FROZEN_BEFORE_VALIDATION_SCORING`; score freeze `SCORES_FROZEN_BEFORE_LABELS` (labels-loaded false, validation labels not opened, clean-latent oracle parity 0.0) |

**Total private provenance checks:** **3/3 checkpoints, 34/34 model/feature/score files, 2/2 fit metadata files, 0 mismatches.** No private arrays were modified; no validation rescoring or new feature extraction was performed.

## 3. Available frozen arrays for CPU-first headroom diagnostics

Inspected read-only headers/metadata (no label content):

- Per-seed validation embeddings (`validation_embeddings_s{2027,2028,2029}.npz`):
  - `clean`: shape `(18242, 4, 128)` — all four clean modality embeddings for 20 validation participants/18,242 epochs.
  - `corrupted_target`: shape `(8, 18242, 128)` — corrupted-target modality embedding for each of the eight existing CMJ-0B conditions. Other three modality embeddings remain in `clean`, so the observed latent for condition `c` and target modality `k` can be reconstructed by replacing modality `k` in `clean` with `corrupted_target[c]`. No new feature extraction is needed.
- Per-seed source-train embeddings (`source_train_embeddings_s{2027,2028,2029}.npz`): key `clean`, shape `(80698, 4, 128)`; available for the separate source-only ridge-grid expansion substudy.
- Quality features: `validation_quality_features_v1.npz` keys `clean` `(18242, 4, 9)` and `corrupted_target` `(18242, 8, 9)`; source quality features present.
- Saved ridge predictor parameters (`ridge_predictors.npz`): 72 arrays (18 per seed/target pair: xmean/xstd/ymean/ystd/W/b), sufficient to compute predicted-latent ridge reconstruction `f_m(z_-m)` on CPU without refitting.
- Source target means (`source_means.npz`), residual/quality calibration arrays present.
- Frozen arm logits (`validation_arm_logits_v1.npz`): shape `(26, 9, 3, 18242, 5)` — 26 existing arms, 9 streams (clean + 8 conditions), 3 seeds, 18,242 validation epochs, 5 classes. Existing arms include Source-Only, quality-guided ridge, corruption-oracle predicted-latent ridge, masked-fusion/mean-imputation controls and clean-latent replacement oracle.
- Saved detection ratios (`validation_detection_ratios_v1.npz`): shape `(3, 3, 9, 18242, 4)` — 3 detector policies (`residual_ridge`, `residual_mlp`, `quality`), 3 seeds, 9 streams, 4 modality ratios. Enables attribution/intervention disagreement diagnostics without rescoring or retuning detectors.
- Frozen CMJ-0B source checkpoints contain the trained full model state including gate/classifier weights; gate/classifier logits for new CPU action transforms can be computed from existing embeddings with frozen weights (potential Python CPU dependency stack already available; parity to saved arms will be required in execution).

## 4. CPU-first feasibility and readiness

**Ready for proposed CMJ-0C3-H-E execution after approval** (not executed now):

1. **No refitting/no feature extraction required** for main headroom diagnostics: existing embeddings, ridge predictors and source means suffice for Source-Only, masking, mean imputation, full latent replacement, partial replacements `α ∈ {0, 0.25, 0.5, 0.75, 1}`, corruption-oracle fixed actions and label-informed action oracles.
2. **Expected CPU workload:** small gate/classifier networks over 18,242 epochs × 9 streams × 3 seeds × ~25 unique actions. Planning projection is ≤0.10 CPU core-hours, GPU 0 h, private output ≤300 MB; proposed execution caps are CPU ≤0.25 core-hours, GPU 0, storage ≤500 MB, dataset acquisition 0; profile/parity check first and stop if projected >80% of caps. Dense action logits can be stored compressed/float32 in private storage and never committed.
3. **Label isolation:** action logits for all candidate interventions can be computed without validation labels and frozen before the post-score diagnostic analyzer opens validation labels. Label-informed oracles are computed only in the analyzer on frozen logits and are marked strictly diagnostic/non-deployable.
4. **Separate ridge-grid substudy:** source embeddings and fit/select/calibrate roles are available for a separately frozen source-only ridge-grid expansion; it must not be mixed into the main headroom comparison.
5. **Blockers:** none for preparation; **execution blocked pending researcher approval of the protocol and all unresolved decisions in `CMJ_0C3H_GAP_REPORT.md`**. No dev_test/sealed labels are needed or accessed; no online adaptation, SIGReg, CMJ-0C3-E, CMJ-0M or CMJ-1 work is authorized.
