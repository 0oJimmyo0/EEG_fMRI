# A3-9E Distinguishing Accuracy and Frozen Primary FUSE2 Contrasts
**Status:** `A3_9E_ANALYSIS_VERIFIED`; primary inference uses FUSE2 ordinary epoch-20 raw scores, 10 shape-level paired contrasts (df=9), seeds averaged equally within shape, Holm-3, exact sign-flip sensitivity, LOSO and seed ranges.

## A(target,q) point table (seed-average, mean over 10 shapes; direction and pooled tables below)

| Target | q | A(target,q) mean |
|---|---:|---:|
| color_diff | 0 | 0.4510 |
| color_diff | 0.1 | 0.9792 |
| color_diff | 0.25 | 0.9975 |
| color_diff | 0.5 | 0.9983 |
| color_diff | 0.75 | 0.9991 |
| color_diff | 0.9 | 0.9966 |
| color_diff | 1 | 0.3867 |
| texture_diff | 0 | 0.5490 |
| texture_diff | 0.1 | 0.9148 |
| texture_diff | 0.25 | 0.9688 |
| texture_diff | 0.5 | 0.9808 |
| texture_diff | 0.75 | 0.9825 |
| texture_diff | 0.9 | 0.9674 |
| texture_diff | 1 | 0.7391 |

## Direction and target-specific pooled delta tables

| Target | delta | Low-q direction | High-q direction | Pooled mean | Pooled shape SD |
|---|---:|---:|---:|---:|---:|
| color_diff | 0 | 0.4510 | 0.3867 | 0.4189 | 0.0609 |
| color_diff | 0.1 | 0.9792 | 0.9966 | 0.9879 | 0.0090 |
| color_diff | 0.25 | 0.9975 | 0.9991 | 0.9983 | 0.0017 |
| color_diff | 0.5 | 0.9983 | — | 0.9983 | 0.0024 |
| texture_diff | 0 | 0.5490 | 0.7391 | 0.6440 | 0.0535 |
| texture_diff | 0.1 | 0.9148 | 0.9674 | 0.9411 | 0.0311 |
| texture_diff | 0.25 | 0.9688 | 0.9825 | 0.9756 | 0.0199 |
| texture_diff | 0.5 | 0.9808 | — | 0.9808 | 0.0169 |

## M(delta) pooled across targets

| delta | Shape mean | Shape SD | Shape values |
|---|---:|---:|---|
| 0.0 | 0.5315 | 0.0069 | 0.531, 0.530, 0.539, 0.523, 0.524, 0.534, 0.533, 0.534, 0.544, 0.523 |
| 0.1 | 0.9645 | 0.0143 | 0.965, 0.982, 0.960, 0.975, 0.972, 0.983, 0.960, 0.950, 0.937, 0.961 |
| 0.25 | 0.9869 | 0.0100 | 0.988, 0.997, 0.993, 0.993, 0.990, 0.997, 0.984, 0.975, 0.965, 0.989 |
| 0.5 | 0.9895 | 0.0085 | 0.989, 0.999, 0.995, 0.994, 0.990, 0.999, 0.985, 0.985, 0.970, 0.990 |

## Frozen primary hypotheses

| H | Contrast | Estimate | 95% CI | t (df=9) | raw p | Holm p | Exact sign-flip p | Reject Holm .05 | LOSO mean range | LOSO Holm p range | Seed estimate range |
|---|---|---:|---|---:|---:|---:|---:|---|---|---|---|
| H1 | M(0.10)-M(0) | +0.43305 | [+0.41935, +0.44674] | +71.525 | 0.00000 | 0.00000 | 0.00098 | True | [+0.4309, +0.4375] | [0.0000, 0.0000] | [+0.4004, +0.4534] |
| H2 | M(0.50)-M(0.10) | +0.02502 | [+0.01962, +0.03041] | +10.493 | 0.00000 | 0.00000 | 0.00098 | True | [+0.0238, +0.0260] | [0.0000, 0.0000] | [+0.0206, +0.0373] |
| H3 | A_color(0.10 pooled)-A_texture(0.10 pooled) | +0.04681 | [+0.02126, +0.07236] | +4.144 | 0.00251 | 0.00251 | 0.00195 | True | [+0.0390, +0.0514] | [0.0021, 0.0069] | [+0.0323, +0.0553] |

Shape-level contrast values:

| H | Shape 0..9 values |
|---|---|
| H1 | +0.4346, +0.4520, +0.4213, +0.4517, +0.4477, +0.4488, +0.4271, +0.4158, +0.3927, +0.4387 |
| H2 | +0.0232, +0.0176, +0.0344, +0.0193, +0.0178, +0.0158, +0.0244, +0.0356, +0.0333, +0.0288 |
| H3 | +0.0647, +0.0199, +0.0169, +0.0051, +0.0303, +0.0205, +0.0625, +0.0867, +0.1175, +0.0441 |

Descriptive only beyond frozen primary H1/H2/H3; no iid row/block/seed inference; limited shape population (10 shapes) and historical exposure disclosed.
