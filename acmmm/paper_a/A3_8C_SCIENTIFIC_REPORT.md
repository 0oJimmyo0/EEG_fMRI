# A3-8C Scientific Report — Shortcut Audit and Matched Same-Speaker Quartets

**Date:** 2026-12-27  
**Branch/HEAD:** `codex/acmmm-audit` / starting `e9c2ef0f12b84adefba9493a4562a9fadb7a263c`  
**Status:** `A3_8C_COMPLETE_VERIFIED_STOP_AFTER_A3_8C`  
**Scope:** existing cached CREMA-D manifests/features and A3-8B checkpoints only; CPU-only; no training, new datasets, installs, sealed access, matched-strata expansion, manuscript, ICME, or Paper B work.

## 1. Summary of deliverables

- **Novelty/shortcut audit:** `A3_8C_NOVELTY_AND_SHORTCUT_AUDIT.md`, `receipts/A3_8C_PREFLIGHT_AUDIT_RECEIPT.json`.
- **Frozen protocol:** `A3_8C_FROZEN_PROTOCOL.json` (`95ff042a1da14eedf21fd4c794c5c33786e4c3cf968152427522f2cb3c8b93f5`), frozen before any quartet checkpoint outcome; frozen A3-8B checkpoints/temperatures/decisions in `receipts/A3_8C_FROZEN_A3_8B_ASSETS_RECEIPT.json`.
- **Construction/certification:** `A3_8C_CONSTRUCTION_CERTIFICATION.md`, `receipts/A3_8C_CONSTRUCTION_RECEIPT.json`.
- **Frozen-checkpoint evaluation:** `A3_8C_RESULTS_TABLE.md`, `receipts/A3_8C_ANALYSIS_RECEIPT.json`.
- **Independent verification:** `receipts/A3_8C_GATE4_VERIFY_RECEIPT.json` (`A3_8C_GATE4_VERIFIED`, 8/8 checks, 9 tampers rejected).
- **Prospective design:** `A3_8D_PROPOSED_DESIGN.md` (design only; not executed).
- **Failures preserved:** `A3_8C_FAILURE_LOG.md`.

## 2. Novelty and official SynIB reconciliation

Counterfactual/matched audio-visual benchmarks, XOR/synergy tests, and additive diagnostics are established: SynIB (`arXiv:2606.09853v1`) introduces synthetic XOR and CREMA-D-Irony; C3PO (2608.05381), OmniHalluc-L (2606.03614), AVHBench (2410.18325), CVPR 2024 dubbed counterfactual pairs (2304.05600), When Vision Speaks for Sound (2605.16403), CIViC (2610.15327), MSCR (2610.24395), PID (2302.12247), EMAP (2010.06572), and the unified information-theoretic survey (2609.14421) cover paired counterfactuals, cross-modal shortcuts, and interaction diagnostics. A3-8C does **not** claim a new theorem class or first benchmark.

**Official SynIB reconciliation:** Appendix H.2 defines `HAP ↔ {SAD,FEA,DIS,ANG}` and NEU paired with any non-matching label uniformly random, with mutant count `⌊αN̄⌋`. The pinned official clone `kkontras/SynIB` commit `3f3d3b86b7487a51175fe362e3b911ddd4c06e16` (`dataloader.py` SHA `1f365274…`) implements the same map, but uses `round(α·mean)` rather than floor and NEU fallback `np.where(labels_np != src_label)[0]` (non-neutral rows). Cached manifests follow the clone; all three roles/rows and official contradiction pairs remain unmodified. The 19-cell cached support (including five NEU-base cells) is preserved; quartets use only official HAP/negative contradictory pairs and NEU is excluded.

**Shortcut audit:** metadata shortcuts are near-deterministic on original data: exact recording match predicts label with accuracy/AUROC 1.000 in every role; source-train Laplace lookup gives development accuracy/AUROC same-speaker .993/.979, same-sentence .989/.966, same-intensity .887/.661, donor-reuse .862/.871, equal-weight combined .999/1.000. Donor clips are reused up to 6× (train) and 3–4× (other roles); reused rows are overwhelmingly ironic. Parsed clip emotion-token match is perfect target leakage (1.000) and is flagged/excluded from legitimate controls. These findings quantify **metadata predictability in the dataset**, not causal neural exploitation.

## 3. Quartet construction and exact certificates

Using the role-local common feature pool, outcome-blind deterministic selection produced clip-disjoint quartets with zero reuse, all speakers, balanced negative emotions: primary `256/56/59/79` quartets (`1,024/224/236/316` rows) in train/select/assess/development. Stronger variants: sentence-matched `42/10/10/13` (development all sentence `IEO`, 13/14 speakers) and intensity-token-matched `194/42/45/62` (development all token `XX`, 14/14 speakers); non-XX same-intensity quartets are `0` feasible in every role (no relaxation). Weights are explicit speaker-equal `1/(4·n_speakers·n_quartets_speaker)` with a negative-emotion-equal sensitivity.

Exact certificates verified on all manifests: unimodal exact chance (each clip occurs once per label with equal weight/identical feature: AUROC/accuracy/balanced .5, minimum NLL `ln2`); binary additive maximum accuracy `75%` and convex minimum NLL `ln2`; zero additive class-wise mixed-logit contrasts `C_k≡0` (and binary `C_bin≡0` for additive binary); seven-class additive feasibility via per-clip witness `a=6` on own emotion and `b=(6+ln3)/2=3.549306…` on class 6 (strict margin `≥1.099`); nonlinear probability-sum identity `softmax(z)_6=sigmoid(z6-logsumexp(z0..5))` separates witness `p6≤0.00738` vs `≥0.59881` and hard argmax is exact; linear collapse is constant (`5.098612…`) across witness labels, giving chance/NLL `ln2`.

## 4. Frozen-checkpoint results on matched quartets

Frozen original A3-8B temperature/checkpoint/decision assets were used; no retraining or re-selection. On primary development quartets (speaker-equal, seed-averaged, 14 speakers):

- **All five arms have raw NLL > `ln2`** (significantly worse than chance, Bonferroni m=20): ADD2 1.541, ADD7 0.952, ADD7_BIN 1.191, FUSE2 1.066, FUSE7 0.988. Calibrated NLLs remain above `ln2` (0.870–0.995).
- **Ranking signal is partial:** AUROC is at chance for ADD2 (.488, no evidence) but above chance for ADD7 (.618), ADD7_BIN (.587), FUSE2 (.583), FUSE7 (.626). Balanced/quartet accuracy is modest above .5 for ADD2 (.565), ADD7 (.582), ADD7_BIN (.572), FUSE2 (.568), and at chance for FUSE7 (.501). **Exact all-four-pair quartet accuracy is 0.000 for every arm** (independent-random reference .0625); no arm solves a quartet exactly.
- **Mixed-logit contrast:** additive binary ADD2 has `C_bin≈0` (NOT_DETECTED; max class contrast `4.77e-7` as required). ADD7/ADD7_BIN class logits also have zero class-wise contrast (`4.77e-7`) yet probability-sum collapse yields large positive binary contrast (+1.202/+1.050), demonstrating nonlinear collapse creates mixed-signal ordering from additive class logits. FUSE2/FUSE7 have nonzero class-wise contrast (max 1.88/1.32) and positive binary contrast (+.694/+.521).
- **Collapse operators:** hard argmax accuracies are .587 ADD7, .571 ADD7_BIN, .581 FUSE7 with exact4 .009/.002/.002; linear collapse raw AUROC ~.489–.546 and raw NLL 1.038–1.200 (calibrated ~.695 for ADD7/FUSE7), i.e. chance-level separation, consistent with the certificate.
- **Stronger matched variants:** same qualitative picture; all raw NLLs > `ln2`, no exact quartets, sentence n=13 and intensity n=62 are limited and descriptive only.
- **Controls:** constant p=0.5 gives NLL `ln2`, AUROC/balanced/quartet .5, exact4 0; modality-ablated checkpoints (video-only/audio-only) give **exact** AUROC/balanced/quartet .5 for all 5 arms in both ablations, with raw NLL .977–1.413 (non-zero clip bias); legitimate metadata controls are all AUROC .5/balanced .5 on matched quartets (combined NLL .744 primary, .694 sentence, .696 intensity); parsed emotion-token leakage remains perfect only when the target-revealing filename token is illegally exposed. Weight sensitivity changes NLL by <6e-4.
- **Original-to-quartet shift:** raw NLL increases for every arm: ADD2 +0.963 [0.735,1.190], ADD7 +0.471 [0.326,0.617], ADD7_BIN +0.660 [0.471,0.849], FUSE2 +0.588 [0.452,0.724], FUSE7 +0.553 [0.473,0.633]; accuracy drops 0.21–0.33. This is **distribution-shift sensitivity on frozen models, not causal proof of shortcut exploitation**.

## 5. Verdicts and interpretation

1. **Novelty:** **`BOUNDED_AUDIT_AND_CONSTRUCTION_NOVELTY`** — established components are prior art; bounded contribution is the official SynIB reconciliation/metadata shortcut audit, the certified same-speaker distinct-recording quartet construction, and frozen-checkpoint shift evaluation.
2. **Construction feasibility:** **`MATCHED_QUARTET_FEASIBILITY_CERTIFIED`** — primary quartets satisfy all constraints with zero clip reuse and exact certificates; stronger variants have explicitly documented coverage/token limitations and no adaptive relaxation.
3. **Frozen-checkpoint empirical assessment:** **`FROZEN_A3_8B_CHECKPOINTS_FAIL_MATCHED_QUARTETS`** — all arms have above-chance-worse NLL and zero exact quartet solves; several show partial ranking/balanced-accuracy signal and positive mixed-logit contrasts, but none attains additive ceiling-level quartet performance. The failure is a finite-learner/distribution-shift result on frozen features and does **not** contradict or falsify the algebraic XOR/LP/additive certificates.
4. **Shortcut sensitivity:** **`METADATA_SHORTCUTS_HIGH_IN_ORIGINAL_MATCHED_QUARTETS_NEUTRALIZE_LEGITIMATE_CUES`** — original metadata predictability is extreme, while matched quartets equalize legitimate metadata/unimodal controls to chance. This supports the design's validity without implying causal neural exploitation.

## 6. Independent verification and resources

`a3_8c_verify.py` (zero production imports) passed **8/8 checks**: freeze/pin hashes; 25 frozen checkpoint hashes/temperatures/decisions; independent reconstruction of all 12 quartet manifests (hashes identical); independent constraints/certificates; independent forward predictions on all 25 checkpoints × 3 variants (max forward abs error `2.38e-7`); reconstruction of metrics, speaker-aware uncertainty, decisions, distribution shift, collapse, ablations, weights; metadata/chance controls; **9 tamper tests rejected**. Resources: CPU-only **≤0.012/12 core-h** conservative (timed main runs 16.08 CPU-seconds), GPU `0`, private stage `2,104,690` B (`4.4M` du)/`2 GiB`, public new files `1,341,917` B excluding the resource receipt, 0 downloads/installs/new datasets/sealed access. See `receipts/A3_8C_RESOURCE_ACCOUNTING_RECEIPT.json`.

## 7. Stop and prospective next step

A3-8C ends here. `A3_8D_PROPOSED_DESIGN.md` provides a prospective training design with matched arms, controls and falsification criteria; it is not executed. **STOP after A3-8C.**
