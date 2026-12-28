# A3-9C-D Preflight and Frozen Diagnostic Protocol Report

**Date:** 2026-12-28  
**Branch / starting HEAD:** `codex/acmmm-audit` / `76a6c89d62500dfc8044794bea66223ae295b4b0`  
**Status:** `A3_9C_D_PREFLIGHT_VERIFIED` — frozen before diagnostic scoring/new runs; **no material defect found**  
**Protocol:** `A3_9C_D_FROZEN_PROTOCOL.json` SHA-256 `407a71fb4ee60bd4192ad32e5df06b7f36e2980d886dca4a4e8212d46fb91c87`  
**Receipt:** `receipts/A3_9C_D_PREFLIGHT_RECEIPT.json`


## 1. Independent source-to-tensor audit

- A1-E1A provenance/checkpoint/feature verification passed: feature provenance status verified, public feature receipt private hash matches, feature replay `VERIFIED`, backbone training verification all checks true; all 8 feature array hashes/row-order hashes/shapes/finite match; provenance row mappings match Protocol R manifest for every row/modality; audio-source donor repeated features bitwise identical; pairing counts 459/105/110/146 ironic audio swaps match. A1-E1A supervision trace: official source-only 6-class Audio_ResNet/Video_ResNet trained on source_train 2,753 rows and selected on source_select 628 rows; feature layer `features["combined"]` 512-D classifier-input with exact hook equality; audio features use `audio_source_clip_id` (swapped ironic audio) and video features use `video_clip_id`; upstream source_train labels used for backbone training and source_select for checkpoint selection (exposed).

- Independent label/pair/q reconstruction directly from clip filenames and original manifest: **rows checked 111408**; pair errors `0`, label errors `0`, state/q errors `0`; role clip/speaker isolation true; normalization source_train-only ddof=0 floor1e-6 hashes match A3-9C preflight and standardized source_train means/stds within 1e-5.

- Metadata oracle on 8,048 fixed/fitted rows: errors `0`, accuracy `1.0`. Synthetic XOR/additive fixture passed: exact XOR `UE=0.6446`, `DE=6.0`, `DS=0`, `DES=0`, identity residual `-1.1e-16`; additive fixture `DE=DS=DES≈0`, `UE=-0.1770≤0`, identity residual `-1.1e-16`; four states balanced 4 each.

- Feature integrity/duplicates/variance: all finite, zero zero-variance dimensions, zero all-zero rows. Audio repeated rows are exact donor-reuse duplicates (source_train 397 repeated rows = 396 repeated donor rows; repeated donor features max diff 0.0), expected from swapped-audio pairing; duplicate distinct eligible clip features are rare (audio 1 source_train/1 development; video 0 source_train/1 source_select/1 development). **Features are strongly low-rank:** 5 PCs explain ≥90% variance in every role/modality; participation ratio 3.43–4.56; 99% variance needs 15–32 PCs (full table in receipt). This is an empirical representation limitation, not a mapping/label defect.


## 2. Frozen deterministic metadata for step 4 diagnostics

- Recording-disjoint familiar-speaker split of source_train eligible recordings: `head_fit=1416` clips, `probe_test=941` clips, all 43 speakers familiar on both sides (disjoint recordings); split hash `9752f9a518a4ac9ddfa476bfc0f30844d34d8808ccba2655c8b740d7abb63d81`.

- Balanced recording-disjoint verification pair set `head_fit`: 684 pairs, states {'00': 171, '01': 171, '10': 171, '11': 171}, unique recordings 1368/1416, hash `0037921224ffdf6db772117c90a2c1580ddd9e8026f2b49bfe9ebf4f69ea3cc7`.

- Balanced recording-disjoint verification pair set `probe_test_familiar`: 452 pairs, states {'00': 113, '01': 113, '10': 113, '11': 113}, unique recordings 904/941, hash `69d7e0b5c421a86bb3ca40af31cdf1fb712b5f9166399958b91f5e787c82b9d5`.

- Balanced recording-disjoint verification pair set `unseen_fixed`: 908 pairs, states {'00': 227, '01': 227, '10': 227, '11': 227}, unique recordings 1816/1850, hash `1495dc309f69c97bd6e9daedeeaee6fb3c357fb805fdfc1b21cbb5e65382ff9e`.

- Familiar-speaker recording-disjoint blocks: `head_fit` 154 blocks (MILP optimal, LP 158.25, 43 speakers, 1232 clips), `probe_test` 98 blocks (LP 104.00, 43 speakers, 784 clips); valid, recording-disjoint, split-disjoint.


## 3. Frozen diagnostics to execute after freeze

- **Step 2:** replay q=.5 FUSE2 E/S controls for both designs and all seeds (20 replays, identical A3-9C settings; record epochs 1,2,5,10,20; epoch-20 and epoch-2 E parity); evaluate fitted pairs, complementary untrained pairs within training blocks, and all speaker-disjoint fixed roles; target-specific NLL/U/AUROC/accuracy, logit magnitude, DE/DS; seen vs unseen recordings; UE=DE/4-mean logcosh identity on crossed evaluations.
- **Step 3:** fully crossed FUSE2 E/S controls on identical existing training blocks (all 16 pairs/block; primary N=3520, sensitivity N=2560; balanced 4 ES each/block), all seeds, 20 epochs, record epochs 1,2,5,10,20; compare existing q=.5 controls at matched epochs and matched optimizer-update pairs (2↔1,10↔5,20↔10 epochs); fitted and held-out fixed-role transfer; no checkpoint tuning.
- **Step 4:** fit-only standardized L2 logistic speaker-ID probes (C=1, audio/video separately) on head_fit, evaluate probe_test with convergence; cosine speaker verification on balanced recording-disjoint pair sets (familiar probe_test and unseen fixed roles), threshold fitted only on head_fit pairs; separately fitted source_train-only FUSE2 S heads/models on head_fit familiar blocks (normalization/head fit excluding probe_test), evaluated on probe_test familiar blocks and fixed unseen roles; probe-test excluded from fitting/normalization.


## 4. Preserved artifacts and gate

- A3-9C frozen protocol/results/training/verify receipts and A3-9B-R manifests unchanged; hash references in protocol. No backbone training, downloads, installs, sealed access, tuning, literature review, publication verdict, architecture search or redesign. If diagnostic alignment finds any material mapping/label/feature/normalization/loss-target/checkpoint-score defect, isolate and STOP before new runs; otherwise proceed to frozen diagnostics and STOP after A3-9C-D.

