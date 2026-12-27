# A3-8F Scientific Report — Attribute-Controlled CoMM Replication

**Date:** 2026-12-27  
**Branch / starting HEAD:** `codex/acmmm-audit` / `35b254e12b6aa9b85be08dea6cbc45a49c2b9810`  
**Status:** `A3_8F_COMPLETE_VERIFIED_STOP_AFTER_A3_8F`  
**Protocol:** `A3_8F_FROZEN_PROTOCOL.json` (`0e3f818a5743958e3cb0e2ec3b7d768d043416570fbd5350f97990d8f725f4d2`)  
**Independent verification:** `A3_8F_VERIFY_VERIFIED` (19/19 checks)  
**Scope:** cached CoMM Trifeatures only; CPU-only; 0 GPU; no downloads, installs, new features/datasets, sealed access, external evaluation, manuscript, ICME, or Paper B work.

## 1. Objective and predeclared protocol

Test whether A3-8D's interaction-utility result replicates on an attribute-controlled CoMM surrogate: same-shape 2×2 attribute rectangles where four distinct cached images share an ordered shape nuisance and cross colors/textures. Two reciprocal mismatch tasks (`color_mismatch`: AC=0, AD=1, BC=1, BD=0; `texture_mismatch`: AB=0, AD=1, CB=1, CD=0) test binary-logit utility `U = ln2 − NLL` with exact identity `NLL = ln2 − C/8 + M`.

Outcome-blind feasibility and a complete protocol were frozen **before any model fitting**:
- Content SHA-256 dedupe and feature consistency across all 26,000 cached PNGs.
- Image-disjoint `(shape,color)` hash-sorted 60/20/20 split of union-train into fit/selection/calibration; untouched union-test evaluation.
- Exact MILP rectangle packing per shape/role with prespecified coverage criteria.
- Matched A3-8D/A3-8B `ArmModel` architectures `ADD2` and `FUSE2` (same optimizer, learning-rate grid, batch size, epochs/patience, early-stopping, calibration, seeds `[42,1027,3407,67,666]`).
- Primary endpoint raw `U(FUSE2)` per task on evaluation, shape-equal weights, model seeds averaged within shape, one-sided shape t (`df=9`), Bonferroni m=2 across tasks, margin 0.01 nats; gate checks and verdict rules fixed before training.

## 2. Outcome-blind feasibility and provenance

- **Content-level dedupe (not filename):** 26,000 cached files → **25,999 unique images**: **23,999 union-train**, **2,000 union-test**. One duplicate content file had `0.0` feature difference and no attribute conflict; 25,999 unique feature hashes matched 25,999 unique image contents; 0 filename-token attribute mismatches.
- **Correction to A3-8E:** A3-8E's filename-level counts (3,000 train / 893 test) are superseded for content feasibility because same-name files across cached seeds can be different rendered images with different features/attributes. No historical A3-8E file was overwritten.
- **Split isolation:** global content train/test overlap **0**, feature overlap **0**, per-seed content overlap **0**. Role image sets are pairwise disjoint.
- **Historical/exposure disclosure:** all cached assets were generated/used before A3-8F. Union-train spans 1,000 attribute combinations and union-test 893; all **893** test combinations and **2,000/2,000** test images share their shape-texture-color combination with some union-train render from another cached seed (20,789 train images share a test combination). This is **not** a pristine unseen combination holdout; the result validates interaction/utility methodology on historically exposed cached features, not combinatorial generalization to new attributes.
- **Role counts / exact packing optima:** fit 14,354 images / **3,573 rectangles**; selection 4,803 / **1,184**; calibration 4,842 / **1,193**; evaluation 2,000 / **484** (7,744 rows). All 40 shape/role MILP solves certified (`status=0`, gap 0); every manifest count equals its certified optimum. Coverage criteria were exceeded in all roles with all 10 shapes, 10 colors and 10 textures covered (minimum rectangles/shape: fit 347, selection 115, calibration 115, evaluation 43). The rectangle construction was preferred; the A3-8E fallback was not used.
- **Certificates:** per rectangle four distinct images, ordered axes `c1<c2, t1<t2`, constant shape nuisance, exact labels `[0,1,1,0]` per task/orientation, additive label contrast 2 (max error 0.0), symmetric slot/image balance, shape-equal weights summing to 1 per task.

## 3. Training, selection and calibration

20/20 candidates trained and 10/10 selected (5 seeds × 2 arms × 2 learning rates); encoder initialization parity across arms true for every seed; parameter counts `ADD2=74,244`, `FUSE2=82,370`. Selection used only selection-role raw NLL; temperature was fit only on calibration rows. All `ADD2` selected checkpoints stayed at the chance boundary (selection NLL ≈ ln2; T at upper bound exp(3), reflecting no exploitable additive signal); all `FUSE2` seeds selected lr=0.003 with selection NLL 0.2097–0.2796 and T 1.87–3.33.

## 4. Evaluation results (union-test 484 rectangles)

### Primary raw `U(FUSE2)` vs 0 (margin 0.01; Bonferroni m=2)

| Task | Mean U | SD | t(9) | p_dir | p_Bonferroni | 95% CI | Decision |
|---|---:|---:|---:|---:|---:|---|---|
| color_mismatch | **0.31894** | 0.19403 | 5.198 | 0.000283 | 0.000566 | [0.18014, 0.45774] | `SUPPORTED_MEANINGFUL_U` |
| texture_mismatch | **0.29915** | 0.19742 | 4.792 | 0.000492 | 0.000985 | [0.15793, 0.44038] | `SUPPORTED_MEANINGFUL_U` |
| combined (descriptive) | 0.30905 | 0.19531 | 5.004 | 0.000368 | — | [0.16933, 0.44877] | — |

`ADD2` stayed at the theoretical additive ceiling: raw U ≈ **−0.000001** in both tasks; AUROC ≈0.500; balanced accuracy ≈0.501; Exact4=0; strict rank=0; max per-orientation |C| `3.58e-07`; max group U `−1.94e-11`; identity max error `1.64e-16`. `FUSE2` raw metrics: AUROC **0.9778/0.9703**, balanced accuracy **0.9289/0.9219**, Exact4 **0.8010/0.7793**, strict ranking **0.9866/0.9390**, C_bin 43.45/41.18, B=C/8 5.43/5.15, magnitude penalty M 5.11/4.85. Paired `FUSE2−ADD2` raw U equals 0.31894/0.29915 with shape-paired p_two 0.000566/0.000985 (`p_Bonferroni(m=4)=0.00226/0.00394`).

### Calibration, decomposition and robustness

- **Calibrated U** (temperature fit on calibration only): color **0.48977**, texture **0.47278**; paired contrasts p_two 2.7e-9 / 5.5e-9. Calibration leaves AUROC/balanced/Exact4/strict unchanged but reduces overconfident magnitude penalty M (≈5.1→1.36) and B (≈5.4→1.85), increasing U. Both phases satisfy the exact NLL/U decomposition identity.
- **Shape-stratified bootstrap** (B=2,000, rectangles as clusters, shared across tasks/arms/seeds): raw U 95% CI [0.2283, 0.4004] color, [0.2075, 0.3803] texture; calibrated [0.4580, 0.5178] / [0.4404, 0.5020]; one-sided 5th-percentile lower bounds all >0.22 raw and >0.44 calibrated.
- **Leave-one-shape-out:** all 10 deletions remain positive: raw color 0.2973–0.3695, texture 0.2809–0.3486, calibrated color 0.4818–0.5072, texture 0.4660–0.4892.
- **Dependence preserved:** color and texture tasks share rectangles; bootstrap resamples whole rectangles preserving both tasks/orientations; no independent-task pooling assumed.

### Controls and gates (all pass)

- **Unimodal zero-slot:** max shape U `−1.20e-05` (all arms/slots/tasks ≤1e-6 bound; AUROC 0.5). `FUSE2` zero-slot fails strongly as expected (U −4.7 to −6.4) because it relies on both slots.
- **Nuisance-only metadata lookup** (shape + unordered source-seed pair, Laplace+1 fit-only): U −0.0088 both tasks; AUROC ≈0.514; p_dir ≈0.96; no positive advantage. Target metadata/filenames excluded from model inputs; filename-token oracle (100% label recovery) explicitly audited and excluded.
- **Slot-swap:** idempotent balanced orientation manifests; ADD2 swap gap ≈0; FUSE2 orientation-0 vs orientation-1 U = 0.3310 vs 0.3069 (color) and 0.3067 vs 0.2916 (texture), both positive; primary averages both orientations equally.
- **Randomized orientation null** (5 masks × 5 seeds, FUSE2 raw): color U −5.08, texture U −4.82 (NLL 5.77/5.51; AUROC ≈0.502/0.504; p_dir ≈1), confirming the benefit is orientation-specific rather than generic magnitude artifact.
- **Gates F1/F2:** manifest/split/certificates, metadata isolation, unimodal bound, nuisance-only null, orientation null and additive bounds all true.

## 5. Verdict and scientific interpretation

**Verdict: `A3_8F_PRIMARY_SUPPORTED_BOTH_TASKS`; `meaningfully_extends_A3_8D = true` under the frozen rule** (all gates pass; both primary tasks ≥0.01 with Bonferroni one-sided p<0.05; calibrated U>0 in both). This is a genuine attribute-controlled replication of A3-8D's interaction-utility finding on cached CoMM image features: nonlinear FUSE2 learns the XOR-like both-attributes-differ structure while ADD2 remains exactly at the additive ceiling, and the advantage survives calibration, controls, shape-level inference, bootstrap and leave-one-shape-out.

**Attribute-specific robustness:** color-mismatch and texture-mismatch utilities are similar in sign and magnitude (raw 0.319 vs 0.299; calibrated 0.490 vs 0.473), both with AUROC >0.97 and strict ranking >0.93; the paired advantage is not driven by one task. Calibration and decomposition show utility is not merely a magnitude artifact, though calibrated U is higher because the raw FUSE2 is overconfident (M penalty); both raw and calibrated endpoints are reported.

**Limits (no overclaim):**
1. Single-modality cached 512-D image features paired in two input slots, **not** image-text or true multimodal cross-modal retrieval. No image-text or independent multimodal generalization claim.
2. All evaluation attribute combinations occur in union-train via other cached renders; split is image-content disjoint, not combination-disjoint/pristine; historical exposure disclosed.
3. Only 10 shape clusters (`df=9`); inference is shape-level with small n. Model seeds are aggregated within shape, not independent cohorts.
4. Cached small synthetic Trifeatures attributes (10 shapes × 10 textures × 10 colors); label structure is binary "same one attribute vs differ both"; does not reproduce CREMA-D seven-class taxonomy or external benchmarks.
5. FUSE2 is not architecturally slot-symmetric; balanced orientation manifests and swap diagnostics quantify residual orientation differences (≈0.015–0.024 U), with both orientations positive.
6. No new data/features/models besides small matched arms; no external validation, manuscript, ICME or Paper B work.

## 6. Independent verification and resources

`a3_8f_verify.py` (zero production imports) independently reconstructed source dedupe/features/split, standardization, all manifests and XOR/additive certificates, exact packing optima, model forward predictions and calibration, selection rules, 2,029 statistics including bootstrap/controls/verdict, **two training replays exact 0.0** (FUSE2 seed67 lr0.003 and ADD2 seed67 lr0.003), and rejected **12/12 tamper** scenarios. Full checks: `A3_8F_VERIFY_RECEIPT.json`.

Resource receipt `receipts/A3_8F_RESOURCE_ACCOUNTING_RECEIPT.json`: CPU conservatively ≤1.2/12 core-hours including failed runs/replays/exploration; 0 GPU; private stage 158,490,955 B apparent (~0.148 GiB; `du` 195 M) plus 4 small logs ≤2 GiB; no downloads/installs/new features/external scoring/sealed access. STOP after A3-8F.
