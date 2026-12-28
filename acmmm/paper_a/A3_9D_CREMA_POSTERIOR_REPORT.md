# A3-9D Part 1: CREMA-D Posterior Compatibility Report
**Date:** 2026-12-28  
**Status:** `A3_9D_CREMA_POSTERIOR_VERIFIED` (frozen before scoring; independent verifier `A3_9D_VERIFY_VERIFIED`)  
**Scope:** CPU-only read-only reuse of saved A3-9C-D speaker-ID test probabilities and saved familiar FUSE2-S epoch-20 logits; no new training, extraction, downloads, installs, or sealed access.
## 1. Artifact verification
- Saved `probes_private_v1.npz`: audio/video classes both equal the sorted 43 speaker IDs (`1001..1061`; exact same class vector), probability columns aligned to class IDs; test speaker vectors equal parsed clip speakers for all 941 probe_test clips; rows finite/nonnegative and sum to 1 within `4.2e-8` (audio) / `4.0e-8` (video).
- Clip mapping/split isolation: probe_test has 941 clips, head_fit 1,416 clips, disjoint; 98 familiar probe_test fully crossed blocks contain 784 distinct probe_test clips, all in probe_test split and disjoint from head_fit and all 154 head_fit blocks. All 16 cell-pair rows per block have consistent speaker/emotion truth; no duplicate pair or same-clip pair; 1,568 rows with 392 rows in each `(E,S)` state.
- Mapping recomputation from saved coefficients/intercepts/means/scales and raw source_train cached features gives exactly the saved argmax for every clip and max probability difference `2.62e-7` (audio) / `1.65e-7` (video), verifying clip/class row mapping.
- Saved familiar FUSE2-S `probe_test_epoch20` logits for all 5 seeds have shape `(1568,2)`, finite values, and block count metadata 98; rows align with the identical reconstructed pair order. Mismatch score is `1 - dot(p_audio, p_video)`; it is a descriptive similarity mismatch over probe softmax outputs, **not** a calibrated probability.
## 2. Primary diagnostic on existing 98 familiar probe_test blocks
| Score | Block-equal AUROC | Global AUROC | E=0 block-equal AUROC | E=1 block-equal AUROC |
|---|---:|---:|---:|---:|
| Posterior mismatch `1-dot(p_a,p_v)` | 0.8804 | 0.8910 | 0.8814 | 0.8807 |
| Saved FUSE2-S epoch-20 (5-seed mean) | 0.5466 ± 0.0138 | 0.5429 ± 0.0124 | 0.5509 | 0.5403 |

FUSE2-S per-seed block-equal AUROC: `0.5580, 0.5407, 0.5644, 0.5365, 0.5332` for seeds 42,1027,3407,67,666; posterior minus mean FUSE2-S block-equal AUROC `+0.3339`, global `+0.3482`, E0 `+0.3305`, E1 `+0.3404`.
**State means (mean of mismatch score; E×S states).**

| State | N | Posterior mean | Posterior median | Posterior std | FUSE2-S mean score (5-seed mean) |
|---|---:|---:|---:|---:|---:|
| E0S0 | 392 | 0.8323 | 0.8988 | 0.1816 | -0.1572 |
| E0S1 | 392 | 0.9816 | 0.9930 | 0.0377 | -0.0047 |
| E1S0 | 392 | 0.8315 | 0.8965 | 0.1852 | -0.1247 |
| E1S1 | 392 | 0.9823 | 0.9934 | 0.0357 | 0.0110 |

The mismatch score cleanly separates S=0 states (`~0.831–0.832`) from S=1 states (`~0.982–0.982`) regardless of E; E-stratified block-equal AUROCs are nearly identical (`0.8814` E0, `0.8807` E1). This is expected from speaker-posterior agreement and is not calibrated probability evidence.
**Ranking comparison to saved FUSE2-S predictions.** Overall Spearman rho mean `0.1211` (range `0.0893–0.1562`), Kendall tau mean `0.0809`; block-equal Spearman mean ranges `0.0558–0.1370` per seed. Thus the posterior mismatch score ranks speaker mismatch much better as a block-level ranker than FUSE2-S on these familiar blocks, while their row-level ranking correlation is modest.
## 3. Descriptive speaker-deletion sensitivity
| Sensitivity (43 speakers) | Mean block-equal AUROC | Std | Min | Max | Max abs delta vs baseline |
|---|---:|---:|---:|---:|---:|
| Delete speaker class from both posteriors and renormalize | 0.8749 | 0.0034 | 0.8637 (speaker 1061) | 0.8819 (speaker 1020) | 0.0167 |
| Delete all blocks containing one speaker (92–96 blocks retained) | 0.8804 | 0.0035 | 0.8740 (speaker 1003, 92 blocks) | 0.8901 (speaker 1020, 96 blocks) | 0.0097 |

Both deletion analyses are descriptive sensitivity checks on the same 98 familiar blocks; they show modest speaker dependence and do not establish unseen-speaker generalization.
## 4. Deterministic class-permutation negative controls
| Control | K | Block-equal AUROC mean | Std | Min | Max | Global AUROC mean |
|---|---:|---:|---:|---:|---:|---:|
| Random global video-class permutations (seed 20261228) | 200 | 0.4977 | 0.0281 | 0.4300 | 0.5620 | 0.4983 |
| Nontrivial cyclic class shifts (1..42) | 42 | 0.4902 | 0.0379 | 0.4220 | 0.5767 | 0.4903 |

Random-permutation 2.5%–97.5% interval `[0.4448, 0.5538]`; empirical p for baseline `(1+#perm≥baseline)/(200+1) = 0.00498` (descriptive). Negative controls are near chance and far below the aligned-probability baseline `0.8804`.
## 5. Supervision/training-set and interpretation limits
- **Different supervision/training sets:** audio/video probes are linear multinomial L2 logistic speakers-ID classifiers fit on 1,416 head_fit recordings with head_fit-only standardization over raw cached 512-D source_train features; saved familiar FUSE2-S models are five fused two-slot MLP heads trained on 154 head_fit blocks (1,232 recordings) with head_fit-only normalization to predict pairwise speaker mismatch S. Probe outputs are 43-class speaker softmax posteriors; FUSE2-S outputs binary mismatch logits. Both evaluate recording-disjoint probe_test blocks and use familiar source_train speakers with upstream A1-E1A backbone source_train/source_select exposure.
- **No unseen-speaker transfer claim:** all 43 evaluation speakers are familiar; deleting a speaker class or a block speaker is descriptive only. The dot product of two probe posteriors is a similarity statistic, not a calibrated same-speaker probability; no posterior calibration or causal mechanism is claimed.
## 6. Historical erratum
- Versioned `A3_9D_ERRATUM_ALL_EPOCH2.md` corrects historical A3-9C/A3-9C-D wording that FUSE2 secondary selection chose epoch 2 in all runs: actual 59/70 FUSE2 E runs chose epoch 2 (primary 35/35; sensitivity 24/35; non-epoch-2 runs are seed 42 epoch 1 in 6 q cells and seed 3407 epoch 3 in 5 q cells). Historical A3-9C/A3-9C-D artifacts remain byte-identical; no numeric result changes.
