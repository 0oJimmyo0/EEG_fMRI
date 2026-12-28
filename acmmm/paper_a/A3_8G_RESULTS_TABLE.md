# A3-8G Results Tables

**Protocol SHA-256:** `96dcd951fd09c530bb1aa7aa06878575968faab41da5146150c02021c9d0fd1e`  
**Analysis receipt:** `receipts/A3_8G_ANALYSIS_RECEIPT.json`  
**Evaluation:** 171 fully crossed same-shape blocks / 5,472 identical rows per target; shape-equal weights; 5 seeds averaged within shape; 10 shape clusters (`df=9`).

## 1. Primary endpoints (one-sided shape t, Bonferroni m=3, margin 0.01)

| Primary endpoint | Mean | SD | SE | t(9) | p_dir | p_Bonferroni | 95% CI | Bonferroni one-sided CI | Decision |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| P1 color `U(FUSE2_color)` > 0 | **0.692025** | 0.001678 | 0.000531 | 1304.02 | 2.33e-25 | 7.00e-25 | [0.69082, 0.69323] | [0.69069, 0.69336] | `SUPPORTED_MEANINGFUL_U` |
| P2 texture `U(FUSE2_texture)` > 0 | **0.651943** | 0.067223 | 0.021258 | 30.67 | 1.02e-10 | 3.06e-10 | [0.60385, 0.70003] | [0.59859, 0.70529] | `SUPPORTED_MEANINGFUL_U` |
| P3 equal-task mean `U` > ln2/2 = 0.346574 | **0.671984** | 0.033463 | 0.010582 | 30.75 | 9.96e-11 | 2.99e-10 | [0.64805, 0.69592] | [0.64543, 0.69854] | `SUPPORTED_ABOVE_SHARED_CEILING` |

Sign-flip sensitivity p_dir = `0.0009766` for all three (2^-10 floor). Calibrated U: color `0.691960`, texture `0.663455`. Primary verdict: **`A3_8G_TARGET_SPECIFIC_UTILITY_SUPPORTED`**.

## 2. Task-specific classifier metrics (seed-averaged, shape-equal)

| Target / arm / phase | NLL | U | AUROC | Bal. acc | Acc | C_bin (general) | B=C/8 | M | Identity max err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| color / FUSE2 raw | 0.00112 | 0.69202 | 1.00000 | 0.99967 | 0.99967 | 102.342 | 12.793 | 12.101 | 0.0 |
| color / FUSE2 calibrated | 0.00119 | 0.69196 | 1.00000 | 0.99967 | 0.99967 | 57.236 | 7.154 | 6.463 | 0.0 |
| color / ADD2 raw/cal | 0.69315 | −0.000001 | 0.50016 | 0.50352 | 0.50352 | 0 | 0 | 0 | 0.0 |
| texture / FUSE2 raw | 0.04120 | 0.65194 | 0.99880 | 0.99048 | 0.99048 | 67.531 | 8.441 | 7.789 | 0.0 |
| texture / FUSE2 calibrated | 0.02969 | 0.66346 | 0.99880 | 0.99048 | 0.99048 | 33.194 | 4.149 | 3.486 | 0.0 |
| texture / ADD2 raw/cal | 0.69315 | −0.000002 | 0.50222 | 0.50015 | 0.50015 | 0 | 0 | 0 | 0.0 |

Generalized block contrast identity `NLL = ln2 − C_bin/8 + M = ln2 − B + M`; identity max error `0.0`. Paired FUSE2−ADD2 raw U = `0.692025` (color, p_two `4.67e-25`, p_Bonf(m=2) `9.34e-25`) and `0.651943` (texture, p_two `2.04e-10`, p_Bonf `4.08e-10`); calibrated `0.691960` / `0.663455`.

## 3. Four-state performance (FUSE2 raw; and frozen A3-8F FUSE2 raw)

| Block state `(color_diff,texture_diff)` | Target-specific color acc / NLL / mean_p | Target-specific texture acc / NLL / mean_p | Frozen A3-8F FUSE2 color acc / mean_p | Frozen A3-8F FUSE2 texture acc / mean_p |
|---|---|---|---|---|
| 00 | 0.9997 / 0.0010 / 0.0004 | 0.9939 / 0.0250 / 0.0071 | 1.0000 / 0.0001 | 1.0000 / 0.0001 |
| 01 | 0.9995 / 0.0017 / 0.0005 | 0.9873 / 0.0551 / 0.9868 | 0.9882 / 0.0185 | 0.0118 / 0.0185 |
| 10 | 0.9994 / 0.0014 / 0.9992 | 0.9923 / 0.0309 / 0.0088 | 0.0304 / 0.0387 | 0.9696 / 0.0387 |
| 11 | 1.0000 / 0.0003 / 0.9997 | 0.9885 / 0.0538 / 0.9874 | 0.9014 / 0.8960 | 0.9014 / 0.8960 |

Frozen A3-8F FUSE2 predicts high probability mainly on state 11 (`mean_p 0.896`) and low on other states, consistent with a shared conjunction-like score; it cannot exceed the shared 75% accuracy ceiling across both targets.

## 4. Reciprocal-target evaluation

| Model / phase | Evaluated on own target | Evaluated on reciprocal target | Reciprocal AUROC | Reciprocal balanced acc |
|---|---|---:|---:|---:|
| color-trained FUSE2 raw | U 0.69202 | U −12.0548 (NLL 12.748) | 0.5128 | 0.5002 |
| color-trained FUSE2 calibrated | U 0.69196 | U −6.4370 (NLL 7.1301) | 0.5128 | 0.5002 |
| texture-trained FUSE2 raw | U 0.65194 | U −7.7594 (NLL 8.4525) | 0.5058 | 0.5007 |
| texture-trained FUSE2 calibrated | U 0.66346 | U −3.4709 (NLL 4.1641) | 0.5058 | 0.5007 |
| ADD2 color/texture raw/cal | U ≈0 | U ≈0 (NLL 0.69315) | ≈0.500 | ≈0.501 |

## 5. Frozen A3-8F checkpoints evaluated on fully crossed A3-8G blocks

| Frozen arm / phase | Target | U | NLL | AUROC | Balanced acc | Acc |
|---|---|---:|---:|---:|---:|---:|
| ADD2 raw/cal | color_diff | −0.0000 | 0.69315 | 0.5003 | 0.5004 | 0.5004 |
| ADD2 raw/cal | texture_diff | −0.0000 | 0.69315 | 0.4976 | 0.5017 | 0.5017 |
| FUSE2 raw | color_diff | −2.2501 | 2.9432 | 0.8734 | 0.7300 | 0.7300 |
| FUSE2 raw | texture_diff | −2.4646 | 3.1578 | 0.8525 | 0.7207 | 0.7207 |
| FUSE2 calibrated | color_diff | −0.3664 | 1.0595 | 0.8734 | 0.7300 | 0.7300 |
| FUSE2 calibrated | texture_diff | −0.4332 | 1.1264 | 0.8525 | 0.7207 | 0.7207 |

Shared-mean ceiling check (identical rows for both targets, same score): FUSE2 raw mean accuracy `0.725358 ≤ 0.75`, mean NLL `3.0505 ≥ ln2/2`; FUSE2 calibrated `0.725358`, NLL `1.0929 ≥ ln2/2`; ADD2 `0.5011`, NLL `0.6931`. All shared ceiling checks pass; no frozen A3-8F model exceeds the shared ceiling.

## 6. Shape-stratified block bootstrap (B=2000, seed 20261227) and LOSO

| Endpoint | Bootstrap mean | 95% percentile CI | p5 lower | LOSO full / min–max | All LOSO >0 |
|---|---:|---|---:|---|---|
| color FUSE2 raw U | 0.6920 | [0.6909, 0.6928] | 0.6911 | 0.6920 / 0.6919–0.6924 | yes |
| texture FUSE2 raw U | 0.6521 | [0.6129, 0.6773] | 0.6189 | 0.6519 / 0.6474–0.6726 | yes |
| mean FUSE2 raw U above ceiling | 0.6721 | [0.6525, 0.6847] | 0.6555 | 0.6720 / 0.6697–0.6823 | yes |
| mean excess above ceiling | — | — | — | 0.3254 / 0.3231–0.3357 | yes |
| color FUSE2 calibrated U | 0.6920 | [0.6912, 0.6926] | 0.6913 | 0.6920 / 0.6918–0.6922 | yes |
| texture FUSE2 calibrated U | 0.6635 | [0.6427, 0.6774] | 0.6464 | 0.6635 / 0.6605–0.6743 | yes |
| mean FUSE2 calibrated U | 0.6777 | [0.6673, 0.6847] | 0.6693 | 0.6777 / 0.6763–0.6831 | yes |

## 7. Controls and gates

| Control | Result |
|---|---|
| Chance reference | NLL=ln2, U=0, AUROC/bal/acc=0.5; shared mean NLL ≥ ln2/2, shared max mean accuracy 0.75; conjunction mean accuracy 0.75 |
| Unimodal zero-slot (new models) | Max shape U `−4.90e-05` (≤1e-6 bound); NLL≥ln2; AUROC 0.5 |
| Nuisance-only metadata lookup (shape + unordered source-seed pair, Laplace+1) | color U −0.00371, AUROC 0.5114, p_dir 0.990; texture U −0.00475, AUROC 0.5154, p_dir 0.892; no positive advantage |
| Nuisance sensitivity (FUSE2 raw) | same-source-seed: color U 0.6917, texture U 0.6423 (n=418); different-source-seed: color U 0.6921, texture U 0.6525 (n=5,054); performance not seed-nuisance-confined |
| Randomized orientation null (block label flip, 5 masks × 5 seeds) | color U −11.7138, AUROC 0.5139, p_dir ≈1; texture U −7.6065, AUROC 0.5082, p_dir ≈1 |
| Slot-swap gaps | ADD2 mean gap ≤0.005; FUSE2 mean gap 1.06–1.50 (color) / 1.81–2.82 (texture), max 11.2–20.1; manifests symmetric and primary averages both orientations; reciprocal-target performance at chance supports target specificity |
| ADD2 additive block certificate | max block NLL violation below ln2 `4.60e-09` (≤1e-6); aggregate U `−6.8e-07` color / `−1.62e-06` texture; identity error `1.13e-16` |
| Gates | F1 manifests/split/certificates, metadata isolation, unimodal, nuisance, orientation; F2 ADD2 bounds; F3 frozen shared ceiling—all true |

## 8. Selected models (20 selected of 40 candidates; seeds `42,1027,3407,67,666`)

| Target / arm | Selected lr / epoch / selection NLL / T per seed |
|---|---|
| color / ADD2 | 42: .001/30/.69315/20.086; 1027: .001/48/.69315/20.086; 3407: .001/28/.69315/20.086; 67: .001/31/.69315/20.086; 666: .001/39/.69315/20.086 |
| color / FUSE2 | 42: .001/99/.00034/2.205; 1027: .001/100/.00021/2.061; 3407: .001/100/.00021/1.868; 67: .001/52/.00253/1.418; 666: .003/88/.00045/1.534 |
| texture / ADD2 | 42: .003/21/.69315/20.086; 1027: .003/44/.69315/20.086; 3407: .003/10/.69315/20.086; 67: .003/18/.69315/20.086; 666: .003/63/.69315/20.086 |
| texture / FUSE2 | 42: .003/9/.03626/1.873; 1027: .001/18/.03768/1.994; 3407: .003/18/.03446/2.234; 67: .003/21/.03908/2.031; 666: .003/14/.04220/2.036 |

Encoder initialization parity across all arms/targets per seed true; parameter counts ADD2 74,244, FUSE2 82,370.
