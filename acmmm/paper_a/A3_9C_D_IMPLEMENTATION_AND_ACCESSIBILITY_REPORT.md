# A3-9C-D Implementation and Accessibility Diagnosis Report
**Date:** 2026-12-28  
**Branch / starting HEAD:** `codex/acmmm-audit` / `76a6c89d62500dfc8044794bea66223ae295b4b0`  
**Frozen preflight protocol:** `A3_9C_D_FROZEN_PROTOCOL.json` SHA-256 `407a71fb4ee60bd4192ad32e5df06b7f36e2980d886dca4a4e8212d46fb91c87` (freeze commit `7eda15806f75b290edd2c9e1a654d57c72aff53c`, committed/pushed before any diagnostic scoring or new control training)  
**Status:** preflight `A3_9C_D_PREFLIGHT_VERIFIED`; diagnostics `A3_9C_D_ANALYSIS_VERIFIED`; independent verifier `A3_9C_D_VERIFY_VERIFIED` (15/15 checks)  
**Scope:** CPU-only implementation/source-to-tensor audit plus frozen diagnostic replays, fully crossed positive controls, and representation-accessibility probes. No backbone training, downloads, installs, sealed access, architecture search, tuning, literature review, publication verdict, or experimental redesign.
## 1. Executive summary
- **No material implementation defect found.** Independent source-to-tensor reconstruction checked 111,408 training/fixed rows directly from clip filenames and original manifests with 0 pair, 0 label, and 0 q/state errors; metadata oracle 8,048/8,048 exact; synthetic XOR/additive fixture passed; role clip/speaker isolation true; A1-E1A checkpoint/feature provenance and all 8 feature array/row-order hashes verified; 870 saved-checkpoint forward comparisons and all 20 replay parity checks exact (`max_abs_diff=0.0`).
- **Implementation/empirical separation.** One pre-freeze implementation bug (pair-greedy recording reuse) and post-freeze diagnostic/verifier code issues (probe class-index mapping, gradient scaling, secondary-epoch parity interpretation, verifier slice/shadowing, optimizer numerical tolerance) were found and corrected before final verification; they are recorded in `A3_9C_D_FAILURE_LOG.md`. The frozen protocol and historical A3-9C artifacts were not modified.
- **Step 2 (q=.5 FUSE2 replays):** on seen source_train blocks, FUSE2 E learns the target strongly by epoch 20: primary fitted `U_E=+0.6346`, AUROC `0.9968`, accuracy `0.9818`; complementary untrained pairs within the same blocks `U_E=+0.6003`, AUROC `0.9881`, accuracy `0.9676` (sensitivity `+0.6211/+0.5855`). On unseen speaker-disjoint fixed roles, epoch-20 `U_E` is strongly negative in both designs (primary `source_select/source_assess/development_assess`: `-0.7382/-0.8691/-0.9112`; sensitivity `-0.6736/-0.8427/-0.6369`) with logits inflated (`mean |s|≈4.0–4.7` vs `≈0.3` at epoch 1). FUSE2 S fitted seen `U_S=+0.1620/+0.1748` at epoch 20 but complementary pairs are negative (`-0.2215/-0.2272`) and fixed roles are near/below chance (`U_S=-0.1117/-0.0938/-0.0917` primary; AUROC `0.4849/0.4945/0.5125`).
- **Step 3 (fully crossed positive controls):** giving FUSE2 all 16 pairs/block raises fitted epoch-20 E utility slightly (primary `U_E=+0.6590` vs `+0.6346`; sensitivity `+0.6566` vs `+0.6211`, AUROC `0.997/0.998`, accuracy `0.989`) but does **not** rescue held-out transfer: epoch-20 fixed-role primary `U_E=-1.172/-1.346/-1.328` (development `-1.3277`), sensitivity development `-1.0285`; S remains at or below chance on fixed roles. Matched optimizer-update comparisons confirm fitted seen-selection utility is close across designs while held-out transfer is null/negative in both; the failure is not explained away by q=.5 block/state cropping alone.
- **Step 4 (accessibility):** source_train-only linear speaker-ID probes on recording-disjoint familiar speakers reach accuracy `0.3475` (audio; balanced `0.3484`, top-5 `0.6716`) and `0.9883` (video; balanced `0.9878`, top-5 `1.0`) vs chance `0.0233/0.1163`. Raw-feature cosine speaker verification is weak for audio (familiar test AUROC `0.5225`, unseen fixed `0.6005`) and modest for video (`0.5847`, `0.7705`), with strong same-emotion similarity confounding. Source_train-only FUSE2 S trained on 154 familiar head_fit blocks fits head_fit (`U_S=+0.1382`, AUROC `0.760`, accuracy `0.700` at epoch 20) but fails recording-disjoint `probe_test` familiar blocks (`U_S=-0.0652`, AUROC `0.547`, accuracy `0.531`) and all unseen fixed roles (`U_S≈-0.10` to `-0.12`, AUROC `0.485–0.510`). Features are extremely low-rank (top-5 PCs ≥91.5% variance in every role/modality; 99% variance needs 15–32 PCs) and source_train features had upstream backbone label exposure.
- **Empirical conclusion (bounded to this stage):** the cached feature representation supports seen-block emotion/identity interpolation and very strong video speaker identifiability, but q=.5 FUSE2 target/speaker learning does not transfer to complementary unseen pairs or unseen speakers; full-crossing controls still overfit/overinflate logits out of distribution. This is an accessibility/transfer limitation of the frozen cached-feature diagnostic setting, not evidence of a source-to-tensor mapping defect, and not a publication verdict.
## 2. Preflight / source-to-tensor audit
- All preflight checks true (15/15): `a1e1a_provenance_checkpoints_features`, `a1e1a_row_mapping_pairing_verified`, `a3_9c_saved_artifacts_structural`, `balanced_recording_disjoint_pair_sets`, `familiar_blocks_valid_disjoint`, `familiar_split_recording_disjoint`, `features_finite_no_zero_var`, `manifest_pin`, `metadata_filenames_consistent`, `metadata_oracle`, `normalization_formula`, `repeat_donor_audio_identical`, `role_isolation`, `source_to_tensor_labels_pairs_q`, `synthetic_xor_fixture`.
- A1-E1A provenance: source-only 6-class Audio/Video ResNets trained on source_train 2,753 rows and checkpoint-selected on source_select 628 rows; features are 512-D classifier-input `features['combined']`; audio features follow `audio_source_clip_id` (ironic donor swaps) and video features follow `video_clip_id`; feature arrays are indexed by frozen Protocol R role order. Exact hashes, row mappings, checkpoints, and replay receipts verified; repeated donor audio features are bitwise identical. Assessment labels were not used for backbone supervision, but source_train labels and source_select selection exposure remain upstream limitations.
- Direct filename/manifest reconstruction: **111,408 rows checked**, pair errors `0`, label errors `0`, state/q errors `0`; role clip and speaker sets are disjoint across all four roles; source_train-only ddof=0 floor-1e-6 standardization verified.
- Metadata oracle: 8,048 rows, 0 errors, accuracy `1.0000`. Synthetic XOR fixture: exact `U_E=0.6446`, `DE=6.0`, `DS=DES=0`, identity residual `-1.1e-16`; additive fixture `DE=DS=DES≈0`, `U_E=-0.1770≤0`, residual `-1.1e-16`.
- Feature diagnostics: all finite; zero zero-variance dimensions; zero all-zero rows. Audio exact duplicate rows are repeated donor feature reuse (source_train 397; source_select 92; source_assess 99; development 127), while duplicate distinct eligible-clip features are rare (audio 1 source_train/1 development; video 0/1/1/1 across train/select/assess/development). Representation is low-rank: top-5 PCs explain 91.5%–93.7% variance, participation ratio 3.43–4.56, 99% variance requires 15–32 dimensions (full table in preflight receipt).
- Frozen split/pairs/familiar blocks reconstructed and hash-verified: source_train familiar split `head_fit=1,416` / `probe_test=941` recordings, 43 familiar speakers both sides, recording-disjoint; pair sets balanced/disjoint (head_fit 684 pairs, 171/state; probe_test familiar 452, 113/state; unseen fixed 908, 227/state); familiar block packing optimal `head_fit=154` blocks (LP bound 158.25, 43 speakers, 1,232 clips) and `probe_test=98` blocks (LP bound 104, 43 speakers, 784 clips), fit/test clip-disjoint and fit excludes all probe_test clips.
## 3. Step 2: q=.5 FUSE2 E/S replay diagnostics
Epoch-20 parity against all saved A3-9C checkpoints/logits and secondary selections is exact (`0.0` state/logits/history difference for all 20 replays; secondary-selected epochs include epoch 1 for sensitivity seed 42 and epoch 3 for sensitivity seed 3407—the other 8 E runs selected epoch 2). Metrics below are 5-seed means; every per-block identity residual is `≤1e-15` (reported full precision in receipt).
**Table 2a. Primary design q=.5 FUSE2 target E (5-seed mean).**
| Epoch | Support | U_E | NLL_E | AUROC_E | Acc_E | mean \|s\| | DE |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | fitted | +0.1221 | 0.5711 | 0.9134 | 0.8115 | 0.37 | +0.581 |
| 1 | complement | +0.1214 | 0.5718 | 0.9106 | 0.8138 | 0.37 | +0.578 |
| 1 | development_assess | +0.0245 | 0.6686 | 0.6429 | 0.6069 | 0.34 | +0.184 |
| 2 | fitted | +0.2150 | 0.4781 | 0.9394 | 0.8749 | 0.63 | +1.107 |
| 2 | complement | +0.2136 | 0.4796 | 0.9385 | 0.8705 | 0.63 | +1.101 |
| 2 | development_assess | +0.0231 | 0.6701 | 0.6475 | 0.6068 | 0.59 | +0.323 |
| 5 | fitted | +0.4261 | 0.2670 | 0.9637 | 0.9157 | 1.70 | +3.180 |
| 5 | complement | +0.4215 | 0.2716 | 0.9604 | 0.9160 | 1.70 | +3.162 |
| 5 | development_assess | -0.1425 | 0.8356 | 0.6468 | 0.6038 | 1.61 | +0.833 |
| 10 | fitted | +0.5589 | 0.1342 | 0.9859 | 0.9548 | 3.12 | +6.081 |
| 10 | complement | +0.5439 | 0.1493 | 0.9781 | 0.9460 | 3.12 | +6.023 |
| 10 | development_assess | -0.4887 | 1.1818 | 0.6491 | 0.6078 | 2.87 | +1.511 |
| 20 | fitted | +0.6346 | 0.0586 | 0.9968 | 0.9818 | 4.66 | +9.264 |
| 20 | complement | +0.6003 | 0.0928 | 0.9881 | 0.9676 | 4.63 | +9.098 |
| 20 | development_assess | -0.9112 | 1.6044 | 0.6481 | 0.6054 | 4.15 | +2.191 |

**Table 2b. Primary design q=.5 FUSE2 target S (5-seed mean).**
| Epoch | Support | U_S | NLL_S | AUROC_S | Acc_S | mean \|s\| | DS |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | fitted | +0.0005 | 0.6927 | 0.5380 | 0.5217 | 0.14 | +0.018 |
| 1 | complement | -0.0072 | 0.7004 | 0.4716 | 0.4824 | 0.14 | -0.013 |
| 1 | development_assess | -0.0040 | 0.6972 | 0.4989 | 0.5002 | 0.14 | -0.001 |
| 2 | fitted | +0.0038 | 0.6893 | 0.5534 | 0.5347 | 0.12 | +0.027 |
| 2 | complement | -0.0077 | 0.7008 | 0.4610 | 0.4742 | 0.12 | -0.019 |
| 2 | development_assess | -0.0026 | 0.6957 | 0.5016 | 0.5066 | 0.12 | +0.002 |
| 5 | fitted | +0.0143 | 0.6788 | 0.6140 | 0.5794 | 0.14 | +0.074 |
| 5 | complement | -0.0167 | 0.7099 | 0.4266 | 0.4475 | 0.14 | -0.051 |
| 5 | development_assess | -0.0040 | 0.6971 | 0.5057 | 0.5019 | 0.15 | +0.003 |
| 10 | fitted | +0.0461 | 0.6471 | 0.6909 | 0.6389 | 0.30 | +0.254 |
| 10 | complement | -0.0565 | 0.7497 | 0.3881 | 0.4125 | 0.29 | -0.158 |
| 10 | development_assess | -0.0154 | 0.7086 | 0.5147 | 0.5127 | 0.32 | +0.019 |
| 20 | fitted | +0.1620 | 0.5311 | 0.8215 | 0.7465 | 0.75 | +1.056 |
| 20 | complement | -0.2215 | 0.9147 | 0.3484 | 0.3857 | 0.72 | -0.505 |
| 20 | development_assess | -0.0917 | 0.7849 | 0.5125 | 0.5116 | 0.76 | +0.052 |

Sensitivity design epoch-20 summaries: E fitted `U_E=+0.6211` (AUROC `0.9964`, acc `0.9809`), complement `+0.5855` (`0.9859`, `0.9584`), fixed roles source_select/source_assess/development `-0.6736/-0.8427/-0.6369` (AUROC `0.6674/0.6467/0.6434`); S fitted `U_S=+0.1748` (`0.8409`, `0.7656`), complement `-0.2272` (`0.3414`), fixed roles `U_S=-0.1104/-0.0821/-0.0836` (AUROC `0.4840/0.5138/0.5183`). Full per-epoch/role values are in `A3_9C_D_AGGREGATE_TABLES.csv` and receipt.
- Seen vs unseen distinction: fitted and complementary pairs are **seen source_train recordings** in two disjoint state subsets of the same blocks; both improve together through epoch 20. Fixed roles are **unseen recordings and unseen speakers**; their E utility becomes strongly negative after early epochs even as AUROC remains ~0.64–0.67 (ranking signal persists but NLL/logit calibration is badly overconfident). Target-S fixed-role AUROC stays ~0.47–0.52, near chance.
- Identity verification: on all crossed/uniform-state evaluations `U_E-(DE/4-mean logcosh(s/2))` and `U_S-(DS/4-mean logcosh(s/2))` residuals are `~1e-16` (within floating precision), including fixed-role per-block identities; requested raw `/2` identity remains a specification discrepancy documented by A3-9C, not used in the frozen `/4` diagnostic.
## 4. Step 3: fully crossed FUSE2 positive controls
Fully crossed controls use the identical source_train training blocks per design (primary 220 blocks / 3,520 rows; sensitivity 160 / 2,560), all 16 distinct cross-modal pairs per block, balanced ES states 4/block, same FUSE2 architecture/preprocessing/optimizer/init/20 epochs, separate E and S models per seed. No checkpoint tuning.
**Table 3a. Fully crossed FUSE2 target E, primary design (5-seed mean).**
| Epoch | Support | U_E | NLL_E | AUROC_E | Acc_E | mean \|s\| | DE |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | train_full | +0.2170 | 0.4762 | 0.9388 | 0.8732 | 0.65 | +1.131 |
| 1 | development_assess | +0.0220 | 0.6712 | 0.6453 | 0.6095 | 0.59 | +0.320 |
| 2 | train_full | +0.3697 | 0.3235 | 0.9567 | 0.9022 | 1.37 | +2.492 |
| 2 | development_assess | -0.0710 | 0.7641 | 0.6422 | 0.6023 | 1.28 | +0.660 |
| 5 | train_full | +0.5450 | 0.1481 | 0.9826 | 0.9469 | 3.07 | +5.940 |
| 5 | development_assess | -0.4655 | 1.1587 | 0.6501 | 0.6052 | 2.81 | +1.487 |
| 10 | train_full | +0.6136 | 0.0795 | 0.9926 | 0.9718 | 4.44 | +8.777 |
| 10 | development_assess | -0.8686 | 1.5617 | 0.6519 | 0.6049 | 4.04 | +2.140 |
| 20 | train_full | +0.6590 | 0.0342 | 0.9975 | 0.9887 | 6.08 | +12.128 |
| 20 | development_assess | -1.3277 | 2.0208 | 0.6504 | 0.6038 | 5.35 | +2.829 |

**Table 3b. Fully crossed epoch-20 fixed-role transfer (5-seed mean).**
| Design | Target | Role | U_target | AUROC | Acc | mean \|s\| |
|---|---|---|---:|---:|---:|---:|
| unrestricted_intensity_slot_sentence | E | source_select | -1.1717 | 0.6548 | 0.6150 | 5.09 |
| unrestricted_intensity_slot_sentence | E | source_assess | -1.3462 | 0.6510 | 0.6072 | 5.36 |
| unrestricted_intensity_slot_sentence | E | development_assess | -1.3277 | 0.6504 | 0.6038 | 5.35 |
| unrestricted_intensity_slot_sentence | S | source_select | -0.0896 | 0.4653 | 0.4768 | 0.58 |
| unrestricted_intensity_slot_sentence | S | source_assess | -0.0556 | 0.5214 | 0.5125 | 0.61 |
| unrestricted_intensity_slot_sentence | S | development_assess | -0.0770 | 0.4888 | 0.4939 | 0.59 |
| xx_slot_sentence | E | source_select | -1.0413 | 0.6720 | 0.6203 | 4.77 |
| xx_slot_sentence | E | source_assess | -1.3135 | 0.6429 | 0.6045 | 5.07 |
| xx_slot_sentence | E | development_assess | -1.0285 | 0.6516 | 0.6159 | 4.56 |
| xx_slot_sentence | S | source_select | -0.0707 | 0.4768 | 0.4743 | 0.52 |
| xx_slot_sentence | S | source_assess | -0.0968 | 0.4649 | 0.4842 | 0.61 |
| xx_slot_sentence | S | development_assess | -0.0573 | 0.5145 | 0.5095 | 0.60 |

**Table 3c. Matched comparison, q=.5 existing ↔ fully crossed (5-seed mean U_target; existing → fully, difference).**
| Match | Design | Target | Fitted seen | Development fixed-role |
|---|---|---|---|---|
| epoch:1 | unres | E | +0.1221 → +0.2170 (+0.0949) | +0.0245 → +0.0220 (-0.0026) |
| epoch:1 | unres | S | +0.0005 → -0.0024 (-0.0029) | -0.0040 → -0.0027 (+0.0014) |
| epoch:1 | xx_sl | E | +0.0981 → +0.1579 (+0.0597) | +0.0229 → +0.0257 (+0.0029) |
| epoch:1 | xx_sl | S | -0.0003 → -0.0028 (-0.0025) | -0.0040 → -0.0043 (-0.0003) |
| epoch:2 | unres | E | +0.2150 → +0.3697 (+0.1546) | +0.0231 → -0.0710 (-0.0941) |
| epoch:2 | unres | S | +0.0038 → +0.0001 (-0.0038) | -0.0026 → -0.0012 (+0.0014) |
| epoch:2 | xx_sl | E | +0.1681 → +0.2753 (+0.1071) | +0.0286 → +0.0003 (-0.0283) |
| epoch:2 | xx_sl | S | +0.0033 → +0.0000 (-0.0033) | -0.0024 → -0.0020 (+0.0003) |
| epoch:5 | unres | E | +0.4261 → +0.5450 (+0.1189) | -0.1425 → -0.4655 (-0.3231) |
| epoch:5 | unres | S | +0.0143 → +0.0032 (-0.0111) | -0.0040 → -0.0005 (+0.0035) |
| epoch:5 | xx_sl | E | +0.3444 → +0.4931 (+0.1487) | -0.0433 → -0.2253 (-0.1820) |
| epoch:5 | xx_sl | S | +0.0138 → +0.0044 (-0.0095) | -0.0013 → -0.0008 (+0.0005) |
| epoch:10 | unres | E | +0.5589 → +0.6136 (+0.0547) | -0.4887 → -0.8686 (-0.3799) |
| epoch:10 | unres | S | +0.0461 → +0.0208 (-0.0253) | -0.0154 → -0.0059 (+0.0095) |
| epoch:10 | xx_sl | E | +0.5072 → +0.5975 (+0.0902) | -0.2641 → -0.5766 (-0.3124) |
| epoch:10 | xx_sl | S | +0.0437 → +0.0226 (-0.0212) | -0.0099 → -0.0056 (+0.0042) |
| epoch:20 | unres | E | +0.6346 → +0.6590 (+0.0244) | -0.9112 → -1.3277 (-0.4165) |
| epoch:20 | unres | S | +0.1620 → +0.1039 (-0.0581) | -0.0917 → -0.0770 (+0.0147) |
| epoch:20 | xx_sl | E | +0.6211 → +0.6566 (+0.0355) | -0.6369 → -1.0285 (-0.3916) |
| epoch:20 | xx_sl | S | +0.1748 → +0.1207 (-0.0541) | -0.0836 → -0.0573 (+0.0263) |
| updates: existing2 vs fully1 | unres | E | +0.2150 → +0.2170 (+0.0020) | +0.0231 → +0.0220 (-0.0011) |
| updates: existing2 vs fully1 | unres | S | +0.0038 → -0.0024 (-0.0062) | -0.0026 → -0.0027 (-0.0001) |
| updates: existing2 vs fully1 | xx_sl | E | +0.1681 → +0.1579 (-0.0103) | +0.0286 → +0.0257 (-0.0029) |
| updates: existing2 vs fully1 | xx_sl | S | +0.0033 → -0.0028 (-0.0061) | -0.0024 → -0.0043 (-0.0019) |
| updates: existing10 vs fully5 | unres | E | +0.5589 → +0.5450 (-0.0139) | -0.4887 → -0.4655 (+0.0231) |
| updates: existing10 vs fully5 | unres | S | +0.0461 → +0.0032 (-0.0429) | -0.0154 → -0.0005 (+0.0149) |
| updates: existing10 vs fully5 | xx_sl | E | +0.5072 → +0.4931 (-0.0141) | -0.2641 → -0.2253 (+0.0388) |
| updates: existing10 vs fully5 | xx_sl | S | +0.0437 → +0.0044 (-0.0394) | -0.0099 → -0.0008 (+0.0091) |
| updates: existing20 vs fully10 | unres | E | +0.6346 → +0.6136 (-0.0209) | -0.9112 → -0.8686 (+0.0426) |
| updates: existing20 vs fully10 | unres | S | +0.1620 → +0.0208 (-0.1412) | -0.0917 → -0.0059 (+0.0858) |
| updates: existing20 vs fully10 | xx_sl | E | +0.6211 → +0.5975 (-0.0236) | -0.6369 → -0.5766 (+0.0604) |
| updates: existing20 vs fully10 | xx_sl | S | +0.1748 → +0.0226 (-0.1523) | -0.0836 → -0.0056 (+0.0780) |

- At matched epochs fully crossed improves fitted seen E utility modestly (primary epoch-20 `+0.0244`; sensitivity `+0.0355`) but worsens held-out development E utility (`-0.4165` primary; `-0.3916` sensitivity). At matched optimizer updates, fitted seen E utility is nearly identical at early updates (`existing2` vs `fully1`: `+0.0020` primary, `-0.0103` sensitivity) and fully crossed is slightly lower at later updates (`-0.0209` primary epoch20 vs fully10); held-out development U is strongly negative in both regimes (primary `existing20=-0.9112` vs `fully10=-0.8686`; sensitivity `-0.6369` vs `-0.5766`). For target S, matched-update fully crossed fitted seen utility is lower (`+0.0208` vs `+0.1620` primary; `+0.0226` vs `+0.1748` sensitivity at existing20 vs fully10) and fixed-role utility remains at chance/negative.
- Thus the fully crossed positive control does not produce positive held-out transfer under either matched-epoch or matched-update comparison; early held-out E performance peaks near epoch 1–2 (~`+0.02–0.03`) before overfitting/overconfidence dominates.
## 5. Step 4: representation accessibility diagnostics
### 5.1 Source_train-only speaker-ID linear probes (head_fit fit, probe_test evaluation)
Standardization and multinomial L2 logistic regression (`C=1`, lbfgs, max_iter 5000, tol 1e-8) were fit using only head_fit recordings; probe_test recordings were excluded from normalization and fitting. All 43 speakers are familiar across source_train backbone training/feature extraction.
| Modality | Chance acc | Chance top-5 | Accuracy | Balanced acc | Top-5 acc | Iter | Gradient max (norm.) | Converged |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| audio | 0.0233 | 0.1163 | 0.3475 | 0.3484 | 0.6716 | 623 | 1.18e-08 | True |
| video | 0.0233 | 0.1163 | 0.9883 | 0.9878 | 1.0000 | 905 | 9.99e-09 | True |

### 5.2 Within-modality cosine speaker verification (raw cached features)
Thresholds were fit only on balanced recording-disjoint head_fit pairs and applied unchanged to probe_test familiar and unseen fixed-role pair sets.
| Modality | Pair set | AUROC | Balanced acc | EER | Same-spk cosine | Diff-spk cosine | Same-emotion cosine | Diff-emotion cosine |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| audio | head_fit_threshold_fit | 0.5486 | 0.5599 | 0.4795 | 0.7591 | 0.7373 | 0.9185 | 0.5779 |
| audio | probe_test_familiar | 0.5225 | 0.5420 | 0.4867 | 0.7518 | 0.7460 | 0.9084 | 0.5894 |
| audio | unseen_fixed | 0.6005 | 0.5264 | 0.4273 | 0.7618 | 0.7009 | 0.8055 | 0.6572 |
| video | head_fit_threshold_fit | 0.6022 | 0.6140 | 0.4357 | 0.7828 | 0.7343 | 0.8866 | 0.6306 |
| video | probe_test_familiar | 0.5847 | 0.5752 | 0.4469 | 0.7868 | 0.7517 | 0.8963 | 0.6422 |
| video | unseen_fixed | 0.7705 | 0.6828 | 0.3018 | 0.8447 | 0.6934 | 0.8330 | 0.7051 |

State-wise cosine means show strong same-emotion similarity even when speakers differ (e.g., audio familiar probe_test state 00 `0.9208` vs state 11 `0.5960`; video `0.9352` vs `0.6460`), consistent with the low-rank/emotion-dominated feature geometry and an empirical confound for speaker verification. Video same-emotion AUROC is `.7618` familiar / `.8951` unseen, while diff-emotion AUROC is `.4889`/`.6835`.
### 5.3 Source_train-only familiar-speaker FUSE2 S heads
Separate FUSE2 S models were fit per seed on 154 head_fit familiar blocks (1,232 recordings; all 16 pairs/block; preprocessing mean/std fit only on these head_fit block recordings, excluding probe_test). Evaluation uses 98 probe_test blocks (784 recordings) and unseen fixed roles; both designs' fixed-role block manifests are separately evaluated.
| Epoch | Support | U_S | AUROC_S | Acc_S | mean \|s\| | DS |
|---:|---|---:|---:|---:|---:|---:|
| 1 | head_fit_familiar | -0.0023 | 0.5114 | 0.5062 | 0.13 | +0.004 |
| 1 | probe_test_familiar | -0.0033 | 0.5027 | 0.5005 | 0.13 | +0.000 |
| 1 | primary_development_assess | -0.0036 | 0.4973 | 0.5066 | 0.13 | -0.002 |
| 2 | head_fit_familiar | +0.0002 | 0.5223 | 0.5088 | 0.09 | +0.006 |
| 2 | probe_test_familiar | -0.0013 | 0.5014 | 0.5018 | 0.08 | +0.000 |
| 2 | primary_development_assess | -0.0014 | 0.5028 | 0.5002 | 0.09 | +0.000 |
| 5 | head_fit_familiar | +0.0043 | 0.5666 | 0.5377 | 0.07 | +0.021 |
| 5 | probe_test_familiar | -0.0003 | 0.5055 | 0.5046 | 0.07 | +0.002 |
| 5 | primary_development_assess | -0.0010 | 0.4949 | 0.4977 | 0.06 | -0.001 |
| 10 | head_fit_familiar | +0.0299 | 0.6267 | 0.5848 | 0.25 | +0.183 |
| 10 | probe_test_familiar | -0.0068 | 0.5206 | 0.5185 | 0.24 | +0.028 |
| 10 | primary_development_assess | -0.0157 | 0.4893 | 0.4887 | 0.23 | -0.014 |
| 20 | head_fit_familiar | +0.1382 | 0.7600 | 0.6997 | 0.76 | +1.033 |
| 20 | probe_test_familiar | -0.0652 | 0.5466 | 0.5311 | 0.70 | +0.144 |
| 20 | primary_development_assess | -0.1000 | 0.4891 | 0.4936 | 0.65 | -0.047 |

At epoch 20 all other fixed-role supports are also near/below chance: primary `source_select/source_assess/development_assess` U_S `-0.1112/-0.1049/-0.1000` (AUROC `0.4879/0.5098/0.4892`), sensitivity `-0.1178/-0.1067/-0.0999` (AUROC `0.4853/0.5033/0.4915`). Familiar head_fit performance is in-sample optimism; disjoint probe_test/transfer is null/negative. Historical upstream backbones saw source_train labels and selected checkpoints on source_select, so even recording-disjoint familiar probes are not label-pristine generalization.
## 6. Discrepancies, failure log, and empirical limitations
- **Implementation discrepancies (not material to final results):** (i) pre-freeze pair-packing bug initially reused recordings within a greedy round (`recording_disjoint_pairs=false`); fixed before the frozen protocol commit and all final pair sets verified disjoint/balanced. (ii) post-freeze diagnostic probe evaluation initially compared class indices against speaker IDs (yielding zero accuracy) and used an unnormalized gradient; corrected to speaker-ID mapping and normalized sklearn objective gradient (`max abs ≈1e-8`, raw ≈1.4e-5 <1e-4), final refit verified. (iii) secondary-selected epoch is not always epoch 2 for sensitivity FUSE2 E (seed 42→epoch 1, seed 3407→epoch 3); parity was correctly checked at each saved `secondary.selected_epoch`, exact 0.0. (iv) verifier initial slice/shadowing bugs and sklearn n_iter numerical variability (audio refit 608 vs receipt 623; video 876 vs 905, same metrics/argmax, max proba diff <1e-5) were resolved with thresholded convergence checks. (v) A3-9C requested raw `/2` identity discrepancy remains as previously documented; `/4` identity is exact (`~1e-16`).
- **Empirical limitations:** (a) frozen cached 512-D features are severely low-rank (top-5 PCs ≥91.5% variance; PR 3.4–4.6) and audio donor reuse causes exact repeated feature rows; (b) A1-E1A backbones and cached features had upstream source_train label supervision and source_select checkpoint selection, and all speaker-ID/familiar probes use familiar speakers; (c) no new features/backbones/tuning/architecture search/literature/publication verdict; (d) diagnostics use 5 seeds and existing small-MLP FUSE2; no causal attribution or external generalization claim; (e) in-sample balanced blocks can support seen interpolation with misleading calibration on shifted speakers.
## 7. Verification, resources, artifacts
- Independent verifier `A3_9C_D_VERIFY_VERIFIED`: 15/15 checks passed; 870 saved-checkpoint forward checks max diff `0.0`; 20 replay parity checks max diff `0.0`; 180 aggregate metric supports recomputed with max diff `0.0`; matched epoch/update comparisons 0 mismatch; splits/pairs/blocks reconstructed and hashes verified; probes/cosine recomputed; public files sanitized. Storage private stage `paper_a-a3_9c_d` ≈ `88.85` MiB apparent; resource accounting receipt `A3_9C_D_RESOURCE_ACCOUNTING_RECEIPT.json` records CPU-only usage well below the 12 core-hour cap, 0 GPU/downloads/installs/sealed access.
- **Public artifacts:** `A3_9C_D_FROZEN_PROTOCOL.json`, `A3_9C_D_PREFLIGHT_REPORT.md`, `A3_9C_D_IMPLEMENTATION_AND_ACCESSIBILITY_REPORT.md`, `A3_9C_D_AGGREGATE_TABLES.csv`, `A3_9C_D_INDEPENDENT_VERIFICATION_REPORT.md`, `A3_9C_D_FAILURE_LOG.md`, `a3_9c_d_preflight.py`, `a3_9c_d_diagnose.py`, `a3_9c_d_verify.py`, `a3_9c_d_reports.py`, receipts `A3_9C_D_{PREFLIGHT,RESULTS,VERIFY,RESOURCE_ACCOUNTING}_RECEIPT.json`; private diagnostics/replays/controls/logits remain only under private stage `private:paper_a-a3_9c_d/*`. **STOP after A3-9C-D.**
