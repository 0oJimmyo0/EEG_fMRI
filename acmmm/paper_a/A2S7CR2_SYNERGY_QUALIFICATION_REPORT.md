# A2-S7C-R2 CoMM Synergy Qualification Report

**Status:** `A2_S7CR2_SYNERGY_DIAGNOSTICS_COMPLETED`  
**Scope:** existing cached CoMM/Trifeatures ResNet-18 pooled features and source metadata only; no new extraction, backbone training, or fusion models. Predeclared protocol in `A2S7CR2_RETROSPECTIVE_PROTOCOL_FREEZE.md` and `A2S7CR2_FROZEN_EXPERIMENT_CONFIG.json`. Receipt: `A2S7CR2_TASK3_SYNERGY_QUALIFICATION_RECEIPT.json`.

## 1. Evaluation protocol

Ten independent generation seeds (42..9042), all allowed unbiased shape-equal test pairs (41,182 pairs total); source attributes and official relation `y=1 iff (texture_i, color_j) in {(t, perm_seed[t])}`; training-only prevalence baseline; source-combo-disjoint 3-fold CV on official training images for probe regularization C in `{0.001,0.01,0.1,1.0}` minimizing multiclass log loss; probes fit on all 2,400 train images and evaluated on the 200 official test images; paired 95% t intervals across 10 generation seeds.

## 2. Oracle and prevalence baseline

- Oracle source-attribute reconstruction matched cached synergy labels **100%** on all 10 seeds (41,182/41,182 pairs). Evaluation positive prevalence mean 0.09827 [0.0967,0.0999]; training prevalence mean 0.10342 [0.0963,0.1105]; a ~10:1 imbalance is ubiquitous.
- Training-only prevalence baseline: NLL 0.3219, AUROC 0.5, AUPRC 0.0983, balanced accuracy 0.5, positive recall 0, predicted-positive rate 0.

## 3. Individual source-attribute decoding

| Feature space | Attribute | Accuracy | Balanced accuracy [95% CI] | NLL |
|---|---|---:|---|---:|
| raw cached 512-d | texture | 0.9515 | 0.9525 [0.9439,0.9611] | 0.1463 |
| raw cached 512-d | color | 0.9935 | 0.9934 [0.9895,0.9972] | 0.0318 |
| raw cached 512-d | shape (secondary) | 0.9620 | 0.9636 [0.9522,0.9750] | 0.1172 |
| historical d32 | texture | 0.8870 | 0.8884 [0.8716,0.9052] | 0.3194 |
| historical d32 | color | 0.9700 | 0.9714 [0.9653,0.9774] | 0.1039 |
| historical d32 | shape (secondary) | 0.8840 | 0.8877 [0.8741,0.9012] | 0.3072 |

Paired raw-minus-d32 balanced accuracy: texture **+0.0641 [0.0430,0.0852]**, color **+0.0220 [0.0146,0.0294]**, shape **+0.0760 [0.0610,0.0909]**. Selected C was 1.0 in all but three raw-texture seeds (C=0.1). Representation evidence criterion passed (raw attribute balanced accuracy CI lower >0.10); PCA-loss criterion passed for texture/color (paired CI lower >0); loss is modest and d32 decoding remains far above chance.

## 4. Attribute-based relational prediction

Using independently trained individual texture and color probes and the official relation rule:

| Feature space / variant | Balanced accuracy [95% CI] | AUROC [95% CI] | AUPRC [95% CI] | NLL [95% CI] | Positive recall | Predicted-positive rate |
|---|---|---|---|---|---|---|
| raw soft probability | 0.968 [0.962,0.974] | 0.9982 [0.9975,0.9990] | 0.988 [0.984,0.993] | 0.0289 [0.0246,0.0331] | 0.941 | 0.096 |
| raw hard rule | 0.973 [0.967,0.980] | 0.9982 | 0.988 | 0.0289 | 0.953 | 0.099 |
| d32 soft probability | 0.910 [0.898,0.921] | 0.9904 [0.9876,0.9931] | 0.941 [0.928,0.954] | 0.0688 [0.0622,0.0754] | 0.830 | 0.091 |
| d32 hard rule | 0.925 [0.914,0.937] | 0.9904 | 0.941 | 0.0688 | 0.866 | 0.099 |

Both raw and historical d32 attribute-relational predictors meet predeclared relational evidence criteria and beat the prevalence baseline by a wide margin; PCA degrades performance modestly but d32 retains high decoding and relational accuracy.

## 5. Corrected S7C model performance and prediction distributions

Across corrected CoMM synergy FULL/D1-D4 cases (140 task/arch/condition/init evaluations × 10 seeds, 35 arch/condition cells):
- All 35 cells have mean NLL above prevalence baseline NLL 0.3219; prediction-distribution positive probabilities concentrate near the prevalence prior and predicted-positive rates are near 0 for interaction architectures (e.g., best interaction cell RES D3 NLL 0.3568, balanced accuracy 0.500, AUROC 0.500, predicted-positive rate ~0, paired NLL-baseline CI [0.023,0.047]; CONCAT/LRTF/MIF similarly AUROC ~0.50).
- Predeclared S7C corrected positive-utility criterion: **0 supported cells**; verdict `NOT_ESTABLISHED_OR_INCONCLUSIVE`. Detailed per-seed metrics and probability quantiles in the receipt.

## 6. Diagnostic interpretation (predeclared separation)

- **Label rule / evaluator:** verified correct; oracle exact; no label defect.
- **Raw representation insufficiency:** not supported — raw cached features decode relevant individual attributes 95–99% balanced accuracy and relational predictor reaches 0.968 balanced accuracy / AUROC 0.998.
- **PCA information loss:** present but modest — paired raw>d32 balanced accuracy differences exclude 0 (texture +6.4 pts, color +2.2 pts), yet d32 relational predictor still reaches 0.910 balanced accuracy / AUROC 0.990 / AUPRC 0.941.
- **Class imbalance:** severe (~9.8% positive), making prevalence/majority baselines strong on NLL and forcing rare-positive recall to be reported explicitly.
- **Training/fusion limitation:** strongest remaining explanation for frozen S7C failure is that the specified small matched fusion models/training/objective do not exploit attribute structure that is linearly decodable and relationally usable; this is an unresolved optimization/fusion/representation-use limitation, not a proven causal mechanism. Inconclusive and cross-zero paired diagnostics are preserved.

## 7. Stop boundary

Diagnostics only; no new fusion models or architecture redesign. **STOP after A2-S7C-R2.**
