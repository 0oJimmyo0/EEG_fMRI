# A3-8B Scientific Report — Identical-Example Taxonomy Validation (Experiment A)

**Date:** 2026-12-27  
**Branch:** `codex/acmmm-audit`  
**Status:** `A3_8B_COMPLETE_VERIFIED_STOP_AFTER_A3_8B`  
**Stop boundary:** Experiment A only; no matched-strata expansion, manuscript, ICME, or Paper B work.

## 1. Provenance and frozen protocol

- **Preflight:** `A3_8B_PREFLIGHT_VERIFIED`; see `A3_8B_PREFLIGHT_REPORT.md` and `receipts/A3_8B_PREFLIGHT_RECEIPT.json`. All 4,920 rows pass strict same-role donor membership, cross-role isolation is 0, labels/opposition and feature alignment are consistent, and all four roles share the exact 19-cell CACHED19 support. The A3-8A `donor_local` weakness is recorded in `A3_8A_DONOR_LOCAL_ERRATUM.md`; historical artifacts are unchanged.
- **Frozen protocol:** `A3_8B_FROZEN_PROTOCOL.json` (`protocol_sha256 e59e9917c8e19f238d795d6525bef006e0c0033827b794bec63ef7ddbd667d26`) frozen before any A3-8B outcomes.
- **Splits:** `source_train=fit` (2,753), `source_select=selection only` (628), `source_assess=calibration only` (661), `development_assess=evaluation only` (878 rows / 14 unseen speakers). This overrides the earlier A3-8A split language.
- **Disclosure:** frozen A1E1A 512-D audio/video features came from backbones trained on `source_train` and selected on `source_select`; `source_assess` and `development_assess` were previously evaluated using these cached features. A3-8B is within-exposure prospective validation, not a pristine unseen dataset. Historical A3-4R/A3-6R outcomes were not used for A3-8B tuning or selection.

## 2. Methods

Five arms used identical rows, standardization (source-train-only per-modality mean/std), encoders (`512→64→64` with GELU and LayerNorm), optimizer (AdamW, `wd=1e-4`), batch size 256, learning-rate grid `{1e-3, 3e-3}`, patience 20, max 100 epochs, seeds `[42,1027,3407,67,666]`, and source-select raw binary NLL for checkpoint/candidate selection:

- `ADD2`: additive binary logits, CE on binary label.
- `ADD7`: additive seven-class logits, CE on seven labels; binary probability is `exp(z6)/sum exp(zk)`.
- `ADD7_BIN`: identical seven additive logits, binary-only BCE on `z6 - logsumexp(z0..z5)`.
- `FUSE2`: nonlinear concat fusion into binary two-class head.
- `FUSE7`: nonlinear concat fusion into seven-class head with probability-sum collapse.

Parameter counts are documented differences (`74,244`; `74,894`; `74,894`; `82,370`; `82,695`). Implementation checks passed (`receipts/A3_8B_IMPLEMENTATION_VERIFY_RECEIPT.json`): analytic logsumexp gradient max error `2.22e-16`, class-probability equivalence max error `1.11e-16`, shift/relabeling invariance, finite gradients, encoder initialization parity across arms for each seed.

A total of 50 candidate fits were run; 25 arm-seed models were selected (all selected epoch 1 except seed 666 `ADD7_BIN` and seed 67 `ADD7`, epoch 2). Calibration was a scalar temperature fitted on `source_assess` only (not evaluation labels). Primary inference used seed-paired example losses averaged over five seeds, speaker-equal means over 14 speakers, paired t (df=13), Bonferroni m=3, ±0.01-nat TOST, and a two-way speaker+donor cluster-robust sensitivity. No hard-argmax NLL/AUROC was used; 36-cell support is categorical only from A3-8A and was not empirically analyzed.

## 3. Results

Full tables are in `A3_8B_RESULTS_TABLE.md`; machine-readable details are in `receipts/A3_8B_ANALYSIS_RECEIPT.json`.

### 3.1 Primary raw binary NLL contrasts

| Contrast | Mean | Speaker 95% Bonf. CI | One-sided p_bonf | Two-way donor CI | Frozen decision |
|---|---:|---:|---:|---:|---|
| ADD2 − ADD7 | +0.0973 | [0.0012, 0.1935] | 0.0234 | [0.0024, 0.1923] | SUPPORTED_MEANINGFUL |
| ADD2 − ADD7_BIN | +0.0473 | [-0.0411, 0.1357] | 0.2486 | [-0.0412, 0.1358] | INCONCLUSIVE |
| ADD7_BIN − ADD7 | +0.0501 | [0.0145, 0.0856] | 1.000 (two-sided 0.0059) | [0.0147, 0.0854] | INCONCLUSIVE (opposite-significant) |

The `ADD7_BIN−ADD7` pre-signed hypothesis was negative, but the observed mean is positive with two-sided Bonferroni p=0.0059: under identical seven logits, seven-class CE yielded lower raw binary NLL than binary-only supervision. The frozen decision is INCONCLUSIVE for the pre-signed direction, and we report the significant reversal explicitly.

### 3.2 Calibration, collapse, fusion, sensitivity

- **Calibration:** source-assess temperature reduced evaluation NLL for every arm (`ADD2 0.5689→0.4886`, `ADD7 0.4781→0.4681`, `ADD7_BIN 0.5252→0.4732`, `FUSE2 0.4726→0.4563`, `FUSE7 0.4289→0.4280`). All three primary calibrated contrasts were INCONCLUSIVE (means `+0.0216`, `+0.0156`, `+0.0060`; CIs include 0). `ADD2` ECE worsened (`0.1085→0.1264`) because temperature was NLL-optimal, not ECE-optimal.
- **Output collapse:** probability-sum collapse preserved useful NLL; hard argmax degraded `ADD7` to accuracy 0.7661/balanced accuracy 0.6195 and `FUSE7` to 0.8023/0.5804. Linear collapse was markedly worse (`ADD7` raw NLL 1.7036, calibrated 0.7221; `FUSE7` 0.8258/0.7042).
- **Fusion (secondary):** `FUSE2−ADD2` raw NLL was `−0.1001` (two-sided Bonferroni p=0.0080, two-way CI `[-0.1727,-0.0275]`); calibrated `−0.0317` (p=0.0271). This is an exploratory NLL/calibration advantage, not balanced-accuracy superiority (`FUSE2` 0.5683 vs `ADD2` 0.5778). `FUSE7−ADD7` was inconclusive (`−0.0459`, CI crosses 0), and `FUSE7` balanced accuracy was near chance (0.4996).
- **Support/weighting:** `ADD2−ADD7` remained positive under example weighting (`+0.0907`, two-way CI `[0.0005,0.1810]`) and 19-cell equal weighting (`+0.7686`, `[0.3953,1.1419]`), but under A3P14 neutral-base exclusion it weakened (`+0.0820`, speaker 95% CI `[-0.0047,0.1688]`, two-way `[-0.0038,0.1678]`) and was labeled `SPEAKER_ONLY_DONOR_SENSITIVE`. `ADD7_BIN−ADD7` remained positive under A3P14 (`+0.0419`, CI `[0.0076,0.0763]`). No 36-cell empirical test was run.
- **Shortcuts:** evaluation composition is severely asymmetric: 738/878 rows are same-speaker (732 non-ironic, 6 ironic), while all 140 different-speaker rows are ironic. A source-train same-speaker rule achieves accuracy 0.9932, balanced accuracy 0.9795, AUROC 0.9795, and NLL 0.0421—dominating every model (best model accuracy 0.8330, best NLL 0.4289). Majority prior accuracy is 0.8337; unimodal probes are near chance discrimination (`video` AUROC 0.4659, `audio` 0.5844). Cross-speaker subset accuracy is only 0.217–0.336 for ADD2/ADD7/ADD7_BIN/FUSE2 and 0.000 for FUSE7.

## 4. Separate verdicts

1. **Output aggregation:** `SUPPORTED_ADD7_OVER_ADD2_RAW_BINARY_NLL`. Seven-class additive CE with probability-sum collapse beats binary additive CE by +0.0973 nats on the primary raw-NLL speaker test, survives two-way donor/speaker robustness, and avoids the severe degradation of hard/linear collapse. This support is raw-NLL only and weakens under A3P14 neutral-base exclusion and disappears under calibration.
2. **Fine supervision:** `ADD7_BETTER_THAN_ADD7_BIN_OPPOSITE_TO_SIGNED_HYPOTHESIS`. With identical seven logits, seven-class supervision beats binary-only supervision by +0.0501 nats (two-sided Bonferroni p=0.0059), opposite the pre-signed direction; calibrated difference is inconclusive. `ADD2−ADD7_BIN` is inconclusive.
3. **Architecture utility:** `EXPLORATORY_FUSE2_NLL_ADVANTAGE_FUSE7_INCONCLUSIVE`. `FUSE2` shows an exploratory lower raw/calibrated NLL than `ADD2` without balanced-accuracy improvement; `FUSE7` versus `ADD7` is inconclusive and `FUSE7` nearly always predicts non-ironic. No broad nonlinear-architecture superiority is claimed.
4. **Calibration:** `NLL_IMPROVED_ALL_ARMS_PRIMARY_CALIBRATED_CONTRASTS_INCONCLUSIVE`. Source-assess temperature improves NLL across arms but removes the raw primary separation; ECE improvement is not uniform.
5. **Shortcut sensitivity:** `SEVERE_SAME_SPEAKER_SHORTCUT_CONFOUND`. Same-speaker/donor-audio structure dominates evaluation; architecture and calibration comparisons must be interpreted as confounded by this shortcut. No shortcut-free claim is made.
6. **LP scope:** `NOT_REINTERPRETED`. A3-8B finite-learner outcomes neither prove nor falsify A3-8A LP feasibility/infeasibility (7-class LP feasible, direct binary LP infeasible); finite-learner failure and LP feasibility are kept separate.

## 5. Independent verification and resources

`a3_8b_verify.py` (zero production imports) passed **15/15 checks** in `receipts/A3_8B_GATE4_VERIFY_RECEIPT.json`: independent reconstruction of all 25 predictions (max forward error `1.75e-6`), candidate/checkpoint selection, temperatures (max T error `1.47e-7`; clipped-vs-unclipped max diff `2.58e-7`), metrics, primary/fusion contrasts, two-way uncertainty, sensitivities, shortcuts, and decisions. Seven representative training replays covering all five arms (including both epoch-2 selected cases) matched histories and checkpoint tensors exactly (`0.0` max abs error). All **7 tamper tests** were rejected (protocol hash, analysis mean, decision, calibration T, predictions, selection value, support mask).

**Resources:** CPU-only, 0 GPU; conservative total ≤`0.062` CPU core-hours of `12` cap; private stage `33,865,139` B apparent (`51M` du) of `2 GiB` cap; 0 downloads, 0 installs, 0 new datasets, 0 sealed access. See `receipts/A3_8B_RESOURCE_ACCOUNTING_RECEIPT.json`.

## 6. Limitations

Cached frozen features carry prior training/exposure history; evaluation has only 14 unseen speakers; donor clips/speakers form one connected component per role; same-speaker label composition is severely confounded; and 19-cell support is sparse (some cells have few rows), so cell-equal weighting changes magnitudes dramatically. Experiment A ends here; no matched-strata expansion or manuscript was produced.
