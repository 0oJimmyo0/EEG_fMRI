# A3-8G Scientific Report — Intended Interaction Audit

**Date:** 2026-12-27  
**Branch / starting HEAD:** `codex/acmmm-audit` / `f70a40b146ffb2eadcf4e6bb8ccc2440d12a9785`  
**Status:** `A3_8G_COMPLETE_VERIFIED_STOP_AFTER_A3_8G`  
**Frozen protocol:** `A3_8G_FROZEN_PROTOCOL.json` (`96dcd951fd09c530bb1aa7aa06878575968faab41da5146150c02021c9d0fd1e`)  
**Independent verification:** `A3_8G_VERIFY_VERIFIED` **18/18 checks**  
**Scope:** cached CoMM only; CPU-only, 0 GPU; no downloads, installs, new features/datasets, sealed access, external evaluation, manuscript, ICME, or Paper B work.

## 1. Why A3-8F needed qualification

A3-8F trained one shared feature-only binary classifier per seed/arm on mixed `color_mismatch` and `texture_mismatch` supports. The A3-8G audit proved that **`color_diff AND texture_diff` exactly solves both A3-8F task supports** (0 errors across all 102,944 rows; color support uses only states `01`/`11`, texture support only `10`/`11`), and that A3-8F models had no task/target metadata inputs. Thus A3-8F’s historical results remain valid for a **shared task-agnostic conjunction/interaction classifier on two two-state projections**, but they cannot distinguish generic/shared interaction utility from target-specific interaction utility. Historical A3-8F artifacts were preserved unchanged (`A3_8G_A3_8F_AUDIT_QUALIFICATION.md`, `receipts/A3_8G_AUDIT_RECEIPT.json`).

## 2. Design: fully crossed blocks and block-level ceilings

Outcome-blind feasibility constructed disjoint same-shape blocks with 2 colors × 2 textures × 2 distinct renders per combination (8 distinct images/block), all 16 cross-render comparisons plus slot reversal = 32 identical rows shared by both targets. This gives balanced four mismatch states `(color_diff,texture_diff) ∈ {00,01,10,11}`, 8 rows each per block; identical examples for color and texture targets; original A3-8F roles preserved.

Certified block-level facts (not assumed quartet bounds):
- **Unimodal/nuisance independence:** each image/slot appears balanced across labels ⇒ single-slot or nuisance-only scores have NLL ≥ ln2 and chance ranking.
- **Additive NLL ≥ ln2:** full 32-row convex optimization over arbitrary per-image slot functions gives min NLL = ln2 (diff `≤4.4e-16`).
- **Conjunction accuracy 75%:** predicting `color_diff AND texture_diff` (1 only state `11`) has mean accuracy `0.75` across the two targets/four states.
- **Shared task-agnostic ceiling:** with identical rows for both targets, a shared predictor must output the same score for opposite labels on states `01`/`10`; max mean accuracy ≤ `0.75` and mean NLL ≥ `ln2/2 = 0.346574` (mean U ≤ `0.346574`).

Feasibility passed prespecified thresholds without relaxation: **fit 1,715 / selection 520 / calibration 525 / evaluation 171 blocks** (54,880 / 16,640 / 16,800 / 5,472 rows), all 10 shapes/colors/textures covered. Protocol and standardization were frozen before any scoring/training outcome.

## 3. Training and primary results

Four separate target-specific classifiers (`ADD2`/`FUSE2` × color/texture) used matched A3-8F architecture, optimizer, LR grid, epochs/patience, seeds and calibration; 40/40 candidates trained, 20/20 selected; encoder-init parity true. Model inputs were only 512-D slot features; no task labels/target metadata.

Primary raw `U(FUSE2)` on evaluation (one-sided shape t `df=9`, Bonferroni m=3, margin 0.01):
- **Color target:** `U = 0.692025` (SD 0.001678, t=1304.0, p_Bonf=7.0e-25, 95% CI [0.69082, 0.69323]) → `SUPPORTED_MEANINGFUL_U`.
- **Texture target:** `U = 0.651943` (SD 0.067223, t=30.67, p_Bonf=3.1e-10, CI [0.60385, 0.70003]) → `SUPPORTED_MEANINGFUL_U`.
- **Equal-task mean utility:** `0.671984` (SD 0.033463, t=30.75 vs ln2/2, p_Bonf=3.0e-10, one-sided Bonferroni lower 0.64543 > 0.346574) → `SUPPORTED_ABOVE_SHARED_CEILING`.

**Verdict:** **`A3_8G_TARGET_SPECIFIC_UTILITY_SUPPORTED`**; all F1/F2/F3 gates pass.

## 4. Distinguishing generic vs target-specific interaction utility

- **Target-specific performance is near-ceiling on each target:** FUSE2 raw AUROC `1.0000` (color) / `0.9988` (texture); balanced accuracy `0.9997` / `0.9905`; NLL `0.00112` / `0.04120`; across all four states accuracy remains 0.987–1.000, with mean predicted probability matching the target label in each state.
- **Reciprocal-target specificity:** color-trained FUSE2 evaluated on texture labels is at chance (AUROC 0.5128, balanced accuracy 0.5002, U −12.05 raw); texture-trained FUSE2 on color labels is at chance (AUROC 0.5058, balanced 0.5007, U −7.76). Thus target-specific models learn target-specific interactions, not a single shared conjunction rule.
- **Generic/shared baseline:** frozen A3-8F shared FUSE2 on the same fully crossed blocks has mean accuracy `0.7254 ≤ 0.75`, raw mean NLL `3.0505 ≥ ln2/2`, and a conjunction-like score profile (high mainly on state `11`); it cannot exceed the shared ceiling. Target-specific mean U `0.6720` exceeds the shared ceiling `0.3466` by `0.3254` nats, with all bootstrap/LOSO sensitivity checks positive.
- **Additive control:** ADD2 stays at the block additive ceiling: aggregate U `−6.8e-7` / `−1.62e-6`, max block NLL violation below ln2 `4.6e-9`; generalized contrast C≈0; identity max error `1.1e-16`. FUSE2 decomposition gives large positive B and M, exact identity error `0.0`; color raw U ≈0.692, texture ≈0.652, calibration leaves or increases U (`0.6920` / `0.6635`).

## 5. Robustness, dependence and controls

- **Shared-block dependence preserved:** shape-stratified block bootstrap (B=2,000) resamples whole blocks shared across targets/arms/seeds; all CIs and one-sided lower bounds positive (color [0.6909,0.6928], texture [0.6129,0.6773], mean [0.6525,0.6847]). Leave-one-shape-out all positive (mean raw 0.6697–0.6823).
- **Nuisance/historical exposure:** nuisance-only lookup (shape + unordered source-seed pair) has U −0.00371/−0.00475, no positive advantage; nuisance sensitivity by same vs different source-seed pairs shows no confinement (same-seed color 0.6917, texture 0.6423). All cached assets and attribute combinations are historically exposed; evaluation blocks share attribute triples with union-train via other renders.
- **Unimodal/orientation controls:** zero-slot max shape U `−4.90e-5`; randomized block label-flip null U −11.71/−7.61 (AUROC ≈0.51), confirming orientation-specific performance.
- **Slot-swap:** manifests include both orientations equally; ADD2 swap gap ≈0, FUSE2 gap non-zero (mean 1.1–2.8 logits) with both orientations balanced in primary metrics. No causal shortcut-exploitation claim is made from performance alone; results establish learned target-specific interaction utility on this surrogate and do not identify a causal mechanism.

## 6. Limitations and conclusion

- Single-modality cached CoMM image features paired in two slots—not image-text or multimodal; synthetic 10-shape/10-color/10-texture attributes; color/texture highly separable by frozen ResNet18 features in this controlled setting, producing near-ceiling U; only 10 shape clusters (`df=9`) and 5 model seeds; historical cache/combo exposure and no pristine held-out attribute combinations.
- **Conclusion:** A3-8F’s shared classifier reflected a conjunction rule that exactly solves both supports and is capped by the shared ceiling. A3-8G resolves the ambiguity: separate target-specific FUSE2 classifiers achieve meaningful raw utility on both targets and equal-task mean utility above the shared `ln2/2` ceiling, while reciprocal-target and frozen shared baselines fail/stay at ceiling and ADD2 stays at the additive bound. This establishes **target-specific interaction utility** (not merely generic/shared interaction utility) within the stated cached-CoMM scope.

Resource accounting is in `receipts/A3_8G_RESOURCE_ACCOUNTING_RECEIPT.json`; independent reconstruction, statistics/verdict checks, two exact training replays and 13 tamper rejections are in `A3_8G_INDEPENDENT_VERIFICATION_REPORT.md`. **STOP after A3-8G.**
