# A3-8G Outcome-Blind Feasibility and Certificate Report

**Status:** `A3_8G_FEASIBILITY_VERIFIED`  
**Receipt:** `receipts/A3_8G_FEASIBILITY_RECEIPT.json`  
**Protocol freeze:** `A3_8G_FROZEN_PROTOCOL.json` (`96dcd951fd09c530bb1aa7aa06878575968faab41da5146150c02021c9d0fd1e`)  
**Source pin:** official CoMM `f1fc87f889892ac6d61ee31659e0f1c46c249d58` (preserved)

## 1. Blocks, roles and construction

Reused verified A3-8F content-deduped cached CoMM feature cache (25,999 unique images; 23,999 train / 2,000 test) and reconstructed original A3-8F roles exactly (fit 14,354; selection 4,803; calibration 4,842; evaluation 2,000). All cached assets are historically exposed; all 893 test attribute combinations historically occur in union-train via other renders (not a pristine combination holdout).

A same-shape block consists of **2 colors × 2 textures × 2 distinct renders per combination = 8 distinct images**. For each block, all **16 cross-render comparisons** (4 render-0-set images × 4 render-1-set images) plus **slot reversal** give **32 identical rows** shared by both targets:

- `y_color_diff = 1[color1 ≠ color2]` (16 positive / 16 negative rows per block);
- `y_texture_diff = 1[texture1 ≠ texture2]` (16 positive / 16 negative rows per block);
- four mismatch states `(color_diff,texture_diff) ∈ {00,01,10,11}` each have **8 rows/block** (4 cross-render pairs × 2 orientations), balanced within every block and shape;
- per-target row weight `1/(10 × n_blocks_shape × 32)`, sum 1 per shape/target.

Blocks are disjoint within and across original roles; all four manifests passed certificate checks (8 distinct images/block, K4,4 cross-render completeness, both orientations, labels/states match image attributes, zero block/image overlap, per-image and per-slot balance).

## 2. Certified packing and prespecified thresholds

Exact MILP per shape/role maximizes disjoint blocks using cell render-pair capacities `floor(n_cell_images/2)`. All 40 solves returned certified status with `mip_rel_gap=0`.

| Role | Certified optimum blocks | Selected blocks | Rows | Min blocks/shape | Shapes/colors/textures | Thresholds (total / per-shape / shapes / colors / textures) | Met |
|---|---:|---:|---:|---:|---|---|---|
| fit | 1,715 | 1,715 | 54,880 | 165 | 10 / 10 / 10 | 800 / 60 / 10 / 8 / 8 | yes |
| selection | 520 | 520 | 16,640 | 50 | 10 / 10 / 10 | 200 / 12 / 10 / 8 / 8 | yes |
| calibration | 525 | 525 | 16,800 | 50 | 10 / 10 / 10 | 200 / 12 / 10 / 8 / 8 | yes |
| evaluation | 171 | 171 | 5,472 | 15 | 10 / 10 / 10 | 80 / 6 / 10 / 8 / 8 | yes |

Evaluation block optima per shape `[0..9]`: `17,17,17,17,19,18,16,15,15,20`. Thresholds were set in the feasibility script before model outcomes; all exceeded without adaptive relaxation.

## 3. Block-level certificates (correct block derivations)

- **Balanced four mismatch states:** each block has 8 rows per state; both targets 16/16 pos/neg; each image appears in 8 rows/target with 4 pos/4 neg, and in each slot 4 rows with 2 pos/2 neg.
- **Unimodal/nuisance independence:** any function of one slot only (or of shape/render-side/source-seed nuisance) gives equal scores to balanced labels ⇒ NLL ≥ ln2, AUROC/balanced accuracy = 0.5.
- **Additive NLL ≥ ln2:** numeric convex minimization over arbitrary per-image slot functions `f,g` on the exact 32-row block (full block, not assumed quartet bounds) gives minimum mean NLL `0.6931471805599456` (color; diff `3.3e-16`) and `0.6931471805599457` (texture; diff `4.4e-16`) = ln2.
- **Conjunction accuracy 75%:** `color_diff AND texture_diff` predicts 1 only state `11`; mean accuracy across both targets and four balanced states = `(1 + 0.5 + 0.5 + 1)/4 = 0.75`.
- **Shared task-agnostic ceiling:** because identical rows are fed to both targets, any shared predictor assigns one score/probability per pair for both labels. On states `01`/`10` labels are opposite, so mean accuracy ≤1/2 there and ≤0.75 overall; min mean BCE on opposite-label states is ln2, so mean NLL ≥ ln2/2 `= 0.34657359027997264` and mean U ≤ ln2/2. Certificate stored in feasibility receipt (`conjunction_accuracy_75pct`, `shared_accuracy_le_75pct`, `shared_mean_nll_ge_ln2_over_2` all true).

## 4. Feasibility cost/artifacts

Feasibility run elapsed `31.61 s`, CPU `32.68 s`; cached feature payload read 60.1 MB (no new feature extraction). Private manifests `blocks/{role}_blocks.json`; public scripts/receipts as listed in final report. No training/scoring outcomes were seen before the feasibility receipt and protocol freeze.
