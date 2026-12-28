# A3-9C Preflight and Frozen Protocol Report

**Date:** 2026-12-27  
**Branch / starting HEAD:** `codex/acmmm-audit` / `f2085795174eaa73f0d0c1689a4476170a3fef9e`  
**Status:** `A3_9C_PREFLIGHT_VERIFIED` — frozen **before any A3-9C training outcome**  
**Protocol:** `A3_9C_FROZEN_PROTOCOL.json` (`protocol_sha256 b22506d64cdf36509d8100c26e42c9cb7f40480736669ba7f1409436d1b9f364`)  
**Receipt:** `receipts/A3_9C_PREFLIGHT_RECEIPT.json`

## 1. Preservation and input checks

- Clean worktree / remote verified at starting HEAD `f2085795174eaa73f0d0c1689a4476170a3fef9e`; no A3-9B-R or historical artifact modified.
- A3-9B-R construction receipt status `A3_9B_R_CONSTRUCTION_VERIFIED` and independent verifier status `A3_9B_R_VERIFY_VERIFIED`; verifier construction-receipt hash matches; all six referenced private manifest hashes/bytes match (`manifest_hashes_match=true`).
- Role manifest pin `27e12281...adb55` verified; 4,920 protocol rows; SynIB pin `3f3d3b86b7487a51175fe362e3b911ddd4c06e16` preserved. Seeds `[42,1027,3407,67,666]`.
- All eight cached 512-D audio/video feature arrays match A1E1A provenance hashes/row-order hashes, shapes `(n_rows,512)`, `float32`, finite; eligible clip-to-feature indices exist for all manifest clips.
- Role isolation: source_train/source_select/source_assess/development_assess clip sets and speaker sets are disjoint.
- A3-9B-R manifest balance/certificate checks re-verified for both primary and sensitivity designs across all seeds × q training supports and fixed selection/calibration/evaluation rows: exact state counts, uniform weights, zero same-recording/duplicate pairs, clip E/S balance, E/S marginals 0.5, slot marginals, and additive zero-gradient certificates.
- Source_train-only standardization stats computed once from all 2,753 source_train rows (ddof=0, floor1e-6; transformed source_train column-mean max abs <1e-5 in float32) and recorded with hashes; reused for every q/design/arm.

## 2. Frozen design and training protocol

- **Primary design:** `unrestricted_intensity_slot_sentence`; **sensitivity:** `xx_slot_sentence`; q grid `[0,.10,.25,.50,.75,.90,1]`.
- **Roles:** source_train fit; source_select selection; source_assess calibration; development_assess evaluation. Exact A3-9B-R nested assignments and fixed fully crossed nontraining roles reused.
- **Models:** exact A3-8B `ArmModel` (`ADD2`, `FUSE2`; parameter counts 74,244 / 82,370), two-class logits; raw mismatch logit `s = logits[:,1] - logits[:,0]`; target `E=1[audio emotion != video emotion]`.
- **Primary fixed budget:** AdamW lr=0.001, batch_size=256, weight_decay=1e-4, 20 epochs, no early stopping and no validation-informed changes; epoch-20 state saved independently. Loss = two-class CE on E with uniform manifest row weights normalized to batch mean 1.
- **Secondary:** same runs continue to epoch 100 with full trajectory recorded; historical A3-8D selection uses source_select equal-block raw binary NLL (clipped sigmoid) with strict `< best_val - 1e-6`, patience 20; secondary selected state is the best state before historical stopping; scalar temperature calibrated on source_assess fixed rows (`logT in [-2,3]`, xatol 1e-10). Secondary results are reported separately from fixed-budget primary results.
- **Pairing:** for each arm/seed the same initialization (`torch.manual_seed(seed)`, `np.random.seed(seed)` reset) is used across q and designs; minibatch permutations use `torch.Generator().manual_seed(seed+100003)` reset per run so epoch permutations are identical across q within each design and across arms; single source_train-only standardization reused across q/designs.
- **Speaker positive control:** `FUSE2` predicting `S` on q=.5 training supports, both designs, all five seeds, same fixed-budget 20-epoch protocol; evaluated against S on fixed development_assess.
- **Checkpointing/resume:** atomic per-run files under private `paper_a-a3_9c`; epoch-20 state for every run; secondary selected state for main runs; saved raw two-class logits for fixed source_select/source_assess/development_assess supports; epoch histories of train loss and source_select NLL/accuracy. CPU-only (torch 2.12.1; CUDA unavailable/not used), ≤12 core-hours.

## 3. Frozen evaluation, identities and inference

- Fixed development_assess rows; **equal-block evaluation** (per-block metrics over 16 rows, then equal block average); NLL is block-equal analytic logistic loss `log(1+e^s)-y*s`; `U_y = ln2 - NLL_y`; targets E, S, 1-S; probabilities `sigma(s)`, threshold `s>=0`; AUROC uses score `s`; accuracy and balanced accuracy; state probabilities and model mean predicted probability per state; agreement (E=S) vs conflict (E!=S) performance; learning curves.
- State means raw `m_es = block-equal mean(s | E=e,S=s)`; `DE=(m10+m11-m00-m01)/2`, `DS=(m01+m11-m00-m10)/2`, `DES=m11-m10-m01+m00`. **Identity note frozen pre-outcome:** with uniform fully crossed states and raw state means, exact algebra yields `UE-US=(m10-m01)/4=(DE_raw-DS_raw)/4`; the requested `UE-US=(DE-DS)/2` holds exactly for centered half-logit state means `m_half=m_raw/2`. Both identities are computed and reported explicitly (tolerance 1e-9); the factor-2 specification discrepancy will be retained, not hidden.
- **ADD2 checks:** `UE<=0` and `DE=DS=DES=0` within tolerance 1e-4 nats/logit.
- **Primary fixed-budget FUSE2 contrasts (primary design only):**
  - H1: `DS(0)-DS(1)>0`
  - H2: `UE(.5)-[UE(0)+UE(1)]/2>0`
  - H3: `UE(.5)>0`
  - Paired effects computed per seed and block (16-row block metrics): per-seed mean effects, seed-averaged block contrasts, full block-level values stored. Inference uses delete-one-speaker jackknife over the G=14 evaluation speakers (remove all blocks incident to the speaker, recompute paired seed-averaged contrasts), jackknife SE `sqrt((G-1)/G Σ_g(θ_-g - mean θ_-g)^2)`, primary `t=θ_full/SE_jack` referenced to `t_{G-1}`, one-sided p; bias-corrected jackknife estimate and leave-one-speaker-out range reported; Holm-3 one-sided step-down at alpha 0.05. Rows, blocks and seeds are not treated as independent population units; small G=14 and dyadic block dependence limitations acknowledged. Sensitivity-design contrasts and all other comparisons are descriptive; no post-hoc tuning.

## 4. Boundaries

No literature review, novelty/publication verdict, experimental redesign, downloads, installs, sealed access, new architectures, or historical artifact modifications. STOP after A3-9C.
