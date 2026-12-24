# A2-S7C-R2 Corrected Scientific Report — CoMM Supervised Correction and Synergy Qualification

**Status:** `A2_S7CR2_COMPLETE_FOR_VERIFICATION` (final independent verification receipt referenced in closeout).  
**Scope:** development-only CoMM corrected supervised reruns/projections and cached-feature synergy diagnostics; unchanged S7C methodology; no new datasets, feature extraction, backbone training, architecture redesign, sealed access, package installs, ICME execution or historical modification.  
**Frozen config:** `A2S7CR2_FROZEN_EXPERIMENT_CONFIG.json` SHA-256 `addc327a060446e064612879f88aa2801921f7c88c1267d5cead436e97b78b6d`; protocol freeze `A2S7CR2_RETROSPECTIVE_PROTOCOL_FREEZE.md` SHA-256 `ed7c4edc2893837a60fa3944875590129c33440ee02eee7ef116926a71ea273c`.

## 1. Summary

- Corrected the remaining A2-S7C CoMM inner-validation PCA defect: 140 selection records and 420 outer models recomputed plus 420 D1–D4-v2 cases; U1 negative control exactly invariant (0/20 changed), while all 120 non-U1 selection records changed under same-platform control.
- Rebuilt combined A2-S7C results with unchanged A2-S7CR non-CoMM A2-S5 outputs. Non-CoMM numeric invariance is exact (max diff 0.0). Corrected CoMM changes are large at prediction/logit level and change primary A2-S7C inferences: **strict and practical-both simultaneous reliance–utility disagreement increases from 12/96 to 16/96**; practical positive G remains 47/96 and negative G 0/96; D4 contracts change from 3 to 5 practical gap increases (7 reductions unchanged).
- Task 3 synergy diagnostics show the official synergy target is exactly reconstructed from source attributes (100% labels), raw cached features decode relevant attributes with 0.95–0.99 balanced accuracy, historical d32 PCA retains 0.89–0.97, and attribute-based relational prediction achieves 0.97/0.91 balanced accuracy (AUROC 0.998/0.990, AUPRC 0.988/0.941, NLL 0.029/0.069 vs prevalence baseline NLL 0.322). Yet corrected S7C fusion models remain near chance (best interaction cell NLL 0.357 vs baseline 0.322; AUROC ~0.50; 0/35 cells supported as positive synergy utility). Synergy learnability is therefore **not limited by raw feature representation or label rule**, but is not realized by the frozen S7C fusion/training setting; PCA causes modest but statistically clear information loss, class imbalance is severe (~9.8% positives), and the cause of model failure is unresolved between optimization/fusion capacity/representation use (no causal claim).
- Task 4 corrected the prior prose error: MIF K=20 bound is 4, not 2; model specifications preserved; parameters, optimizer coverage, gradients and finite differences verified.

## 2. Data, preprocessing correction and qualification

- Pinned official references verified: CoMM `f1fc87f889892ac6d61ee31659e0f1c46c249d58`, MultiBench `49f9be224f342de005b7f001281f33df4301eb22`, EMAP `b14bed3dbb4b2bba417fa4974f113506e596483c`.
- New additive loader `a2s7cr2_comm_v2.load_comm_seed_data_v2` changes only inner validation modality-2 transform from historical `Z1_train_all` to `Z2_train_all`. Source scan documented 66 call sites; no other analogous shared preprocessing defects found; `a2s7cr_core.py:117` is an intentional audit replica only.
- Independent source-to-feature qualification passed across 10 seeds (source identities, 2,400/200 images, 800/200 disjoint combos, pair pools, labels, training-only PCA fit rows, coordinates, centering, split isolation; 0.0 parity max abs; historical defect difference ≥17.51). All sentinel controls rejected (modality swap, basis substitution, PCA sign/rotation, pair permutation, evaluation leakage). Receipt `A2S7CR2_TASK1_PREPROCESSING_QUALIFICATION_RECEIPT.json`; source scan `A2S7CR2_TASK1_SOURCE_SCAN_RECEIPT.json`.

## 3. Corrected CoMM supervised selections, outer models and projections

- Selection gate `A2S7CR2_TASK2_SELECTION_GATE_RECEIPT.json`: 140 records complete corrected + 140 same-platform historical-buggy control; U1 exact invariant (0/20 changed), 120/120 non-U1 changed. Historical stored comparison: U1 exact hp/epochs 20/20 (val NLL diff ≤6.7e-9); non-U1 mostly changed (ADD 19/20, CONCAT 19/20, RES 18/20, LRTF 20/20, MIF 18/20, U2 19/20 any change). Mean historical vs corrected inner-validation NLL dropped markedly with corrected modality-2 basis (e.g., ADD 0.686→0.313, CONCAT 0.828→0.364, LRTF 0.971→0.459, U2 1.105→0.394; MIF 1.155→0.935).
- All 420 outer models and D4-v2 cases recomputed on CPU deterministic; archived D1–D4 and coef_D3 recomputed from corrected teachers; D4-v2 preserves outer-coordinate teacher targets and fixed student inner validation basis.
- Prediction changes historical→R2 across 420 CoMM cases: FULL changed 379/420 (max abs 281.4, mean 2.14), D1 372/420 (max 59.4), D2 372/420 (max 61.1), D3 371/420 (max 172.1), D4 416/420 (max 201.0).
- Corrected full results (`A2S7CR2_CORRECTED_A2S7C_STATISTICAL_RESULTS_RECEIPT.json`) combined with unchanged non-CoMM A2-S7CR cases:
  - Global primary counts historical/R1/R2: strict 12/12/**16** of 96; practical-both 12/12/**16**; opposite 0/0/0; practical positive G 47/47/47; negative G 0/0/0; D4 contrast reductions 7/7/7; increases 3/3/**5**.
  - 10 primary A2-S7C cell classification changes, all CoMM: newly strict/practical-both `comm_share LRTF D3/D4` and `comm_share MIF D3/D4`; G classification reclassifications for `comm_synergy LRTF D1/D2/D3` (positive→inconclusive) and `comm_synergy MIF D1/D2/D4` (inconclusive→positive).
  - 4 CoMM D4 contrast classification changes: `comm_share MIF D4−D1`, `D4−D2` and `comm_synergy LRTF D4−D3` to practical increase; `comm_synergy MIF D4−D3` to inconclusive.
  - Teacher-quality flags: 3 competitive-count rows changed (`comm_share RES 4→6`, `comm_share U1 10→0`, `comm_synergy MIF 2→5`); 3 unstable-count rows changed (`comm_share ADD 10→9`, `comm_share RES 10→9`, `comm_synergy MIF 10→9`). R2 strata: competitive 0 supported/64 empty; noncompetitive 15 strict=practical/4 empty; stable 0 supported/80 empty/8 insufficient; unstable 15/0 empty. Full strata rows in receipt.
  - KL identity max error 3.16e-14; G identity 8.88e-16; CoMM KL rows 56/56 positive KL, 38/56 negative alignment. Multiplicity families unchanged: M=192 L/U, 96 G, 72 D4 contrasts, 384 strata; practical margin 0.005 nats.
  - Non-CoMM R1→R2 numeric differences are exactly 0.0 across cells, contrasts, metrics, KL, teacher quality and strata. Historical preservation and all non-CoMM historical stages remain byte-identical.
- Detailed historical-vs-corrected tables in `A2S7CR2_HISTORICAL_VS_CORRECTED_AGGREGATE_TABLES.md` and corrected tables in `A2S7CR2_AGGREGATE_TABLES.md`; receipt `A2S7CR2_HISTORICAL_VS_CORRECTED_RECEIPT.json`.

## 4. Synergy qualification (Task 3)

Details are in `A2S7CR2_SYNERGY_QUALIFICATION_REPORT.md` and `A2S7CR2_TASK3_SYNERGY_QUALIFICATION_RECEIPT.json`. Core results:

- Official oracle reconstruction exact on 41,182 eval pairs across 10 seeds (100% labels); eval prevalence 0.09827 [0.0967,0.0999], training prevalence 0.10342 [0.0963,0.1105].
- Attribute probes (training-only C selection, source-disjoint test): raw texture balanced accuracy 0.9525 [0.9439,0.9611], color 0.9934 [0.9895,0.9972], shape 0.9636 [0.9522,0.975]; historical d32 texture 0.8884 [0.8716,0.9052], color 0.9714 [0.9653,0.9774], shape 0.8877 [0.8741,0.9012]. Raw-minus-d32 paired balanced-accuracy differences: texture +0.0641 [0.0430,0.0852], color +0.0220 [0.0146,0.0294], shape +0.076 [0.0610,0.0909] → clear but modest PCA information loss, not representation insufficiency.
- Attribute-based relational prediction: raw soft balanced accuracy 0.9682 [0.962,0.974], AUROC 0.9982, AUPRC 0.988, NLL 0.0289, positive recall 0.941, predicted-positive rate 0.096; d32 soft balanced accuracy 0.9095 [0.898,0.921], AUROC 0.9904, AUPRC 0.941, NLL 0.0688, positive recall 0.830, predicted-positive rate 0.091. Both vastly exceed prevalence baseline (NLL 0.3219, AUROC 0.5, AUPRC 0.0983, positive recall 0).
- Corrected S7C models: all 35 task/arch/condition cells have NLL worse than prevalence baseline (best interaction NLL 0.357 vs 0.322; 0 supported primary interaction cells); balanced accuracy ~0.50, AUROC ~0.50, positive recall ~0.00–0.01 for interaction cells. Verdict: `NOT_ESTABLISHED_OR_INCONCLUSIVE` for corrected S7C positive synergy utility.
- Interpretation with predeclared criteria: label defect absent; raw representation sufficient; PCA information loss present but d32 attribute/relational decoding remains high; severe class imbalance present; failure lies in how frozen S7C fusion models/training exploit these features, an unresolved optimization/fusion limitation (not proven causality).

## 5. Architecture and reporting checks (Task 4)

- Model definitions unchanged; all A2-S7C architecture parameter counts match config; optimizer covers all parameters; gradients finite; finite-difference gradient max abs errors: ADD 2e-10, CONCAT 1e-10, RES 1e-10, LRTF 2e-10, MIF 3e-10. RES zero-initialized final residual layer expected upstream zero gradient at init noted as expected.
- Corrected prose: MIF K=20 `fusion_output_dim=3` → centered-logit rank bound **4** (not 2). Scalar binary K=2 heads (LRTF/MIF bound 1 = K−1) are not multiclass bottlenecks; scalar multiclass bottlenecks are MIF K=6/K=10 (bounds 2/2 vs K−1 5/9); non-scalar low-dim multiclass bottlenecks include MIF K=20 bound 4, LRTF K=20 bound 6, CONCAT K=20 bound 12.
- Empty/insufficient strata reported separately from unsupported results (Section 3 above).

## 6. Limitations and stop boundary

Development-only synthetic CoMM benchmark plus existing A2-S5 development artifacts; exploratory diagnostics with 10 generation seeds; probes are simple linear models; no causal claims from descriptive probe-vs-model differences; finite grids/initialization seeds/early stopping; D4-v2 approximate conditional distillation. **STOP after A2-S7C-R2:** no architecture redesign, A2-S7D, additional real-data training, new datasets/extraction, sealed evaluation, package installs, historical modification, ICME execution or manuscript preparation.
