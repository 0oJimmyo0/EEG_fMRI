# A3-9F Frozen Primary Contrasts and Distinguishing-Accuracy Curves
**Status:** `A3_9F_ANALYSIS_VERIFIED`; 10 shape-level paired contrasts (df=9), assignments(3) and seeds(5) averaged equally within shape; Holm-3; exact sign-flip (1024); LOSO; seed/assignment ranges descriptive.

## M(k) pooled across directions and targets

| k | Shape mean | Shape SD | Shape values |
|---:|---:|---:|---|
| 0 | 0.5315 | 0.0069 | 0.531, 0.530, 0.539, 0.523, 0.524, 0.534, 0.533, 0.534, 0.544, 0.523 |
| 1 | 0.5412 | 0.0072 | 0.541, 0.538, 0.549, 0.537, 0.536, 0.543, 0.537, 0.542, 0.557, 0.532 |
| 2 | 0.5531 | 0.0078 | 0.558, 0.550, 0.556, 0.547, 0.544, 0.555, 0.548, 0.556, 0.571, 0.546 |
| 5 | 0.5861 | 0.0092 | 0.595, 0.588, 0.584, 0.576, 0.576, 0.595, 0.581, 0.585, 0.603, 0.578 |
| 10 | 0.6408 | 0.0112 | 0.654, 0.647, 0.631, 0.635, 0.628, 0.652, 0.637, 0.638, 0.658, 0.627 |
| 20 | 0.7132 | 0.0135 | 0.718, 0.723, 0.694, 0.720, 0.695, 0.737, 0.719, 0.709, 0.716, 0.701 |
| 50 | 0.8328 | 0.0171 | 0.832, 0.858, 0.809, 0.854, 0.817, 0.853, 0.835, 0.818, 0.829, 0.823 |
| 100 | 0.9224 | 0.0138 | 0.918, 0.946, 0.908, 0.935, 0.923, 0.940, 0.919, 0.911, 0.905, 0.919 |
| 170 | 0.9645 | 0.0143 | 0.965, 0.982, 0.960, 0.975, 0.972, 0.983, 0.960, 0.950, 0.937, 0.961 |

## Direction-pooled target curves and trapezoidal AUC (k=1..170, log2 k)

| Target | k | A_pool mean | A_pool SD |
|---|---:|---:|---:|
| color_diff | 0 | 0.4189 | 0.0609 |
| color_diff | 1 | 0.4334 | 0.0612 |
| color_diff | 2 | 0.4519 | 0.0636 |
| color_diff | 5 | 0.5016 | 0.0644 |
| color_diff | 10 | 0.5795 | 0.0628 |
| color_diff | 20 | 0.6857 | 0.0479 |
| color_diff | 50 | 0.8445 | 0.0317 |
| color_diff | 100 | 0.9481 | 0.0192 |
| color_diff | 170 | 0.9879 | 0.0090 |
| texture_diff | 0 | 0.6440 | 0.0535 |
| texture_diff | 1 | 0.6489 | 0.0529 |
| texture_diff | 2 | 0.6543 | 0.0523 |
| texture_diff | 5 | 0.6705 | 0.0522 |
| texture_diff | 10 | 0.7020 | 0.0513 |
| texture_diff | 20 | 0.7406 | 0.0473 |
| texture_diff | 50 | 0.8211 | 0.0386 |
| texture_diff | 100 | 0.8968 | 0.0336 |
| texture_diff | 170 | 0.9411 | 0.0311 |

| Target | Normalized trapezoidal AUC mean | SD | Shape values |
|---|---:|---:|---|
| color_diff | 0.66061 | 0.04567 | 0.6975, 0.6460, 0.6223, 0.6024, 0.6408, 0.6484, 0.6449, 0.6712, 0.7675, 0.6651 |
| texture_diff | 0.74629 | 0.04520 | 0.7171, 0.7802, 0.7656, 0.8104, 0.7460, 0.7852, 0.7587, 0.7256, 0.6497, 0.7244 |

## Primary hypotheses

| H | Contrast | Estimate | 95% CI | t(9) | raw p | Holm p | Exact sign-flip p | Reject Holm .05 | LOSO mean range | LOSO Holm p range | Seed range | Assignment range |
|---|---|---:|---|---:|---:|---:|---:|---|---|---|---|---|
| H1 | M(170)-M(1) | +0.42335 | [+0.40954, +0.43715] | +69.382 | 6.7808e-14 | 2.0342e-13 | 0.00097656 | True | [+0.4211, +0.4281] | [1.465e-13, 7.587e-12] | [+0.1965, +0.2227] | [+0.2113, +0.2120] |
| H2 | M(20)-M(1) | +0.17202 | [+0.16141, +0.18263] | +36.679 | 2.0619e-11 | 4.1237e-11 | 0.00097656 | True | [+0.1697, +0.1751] | [8.094e-11, 7.924e-10] | [+0.0772, +0.0919] | [+0.0832, +0.0878] |
| H3 | normalized trapezoidal AUC color - texture over log2(k), k=1..170 | -0.08567 | [-0.14959, -0.02175] | -3.032 | 0.014202 | 0.014202 | 0.019531 | True | [-0.1083, -0.0721] | [0.0004485, 0.03281] | [-0.0683, +0.0074] | [-0.0449, -0.0403] |

Shape-level contrast values:

| H | Shape 0..9 values |
|---|---|
| H1 | +0.4243, +0.4434, +0.4113, +0.4384, +0.4365, +0.4395, +0.4233, +0.4077, +0.3801, +0.4291 |
| H2 | +0.1767, +0.1843, +0.1447, +0.1838, +0.1590, +0.1933, +0.1824, +0.1676, +0.1593, +0.1691 |
| H3 | -0.0195, -0.1342, -0.1433, -0.2080, -0.1052, -0.1368, -0.1138, -0.0544, +0.1178, -0.0593 |

## Reverse endpoint q=1 baseline (separate, never pooled)

| Baseline | Target | Intended U | Alt U | Intended AUROC | Intended acc |
|---|---|---:|---:|---:|---:|
| ordinary_q1_down_k0 | color_diff | -1.9147 ± 0.3761 | -8.6009 | 0.7504 | 0.6857 |
| ordinary_q1_down_k0 | texture_diff | -0.1246 ± 0.3906 | -6.8623 | 0.9270 | 0.8588 |
| existing_swapped_head_q1 | color_diff | -2.9626 ± 0.9878 | -9.7002 | 0.6853 | 0.6197 |
| existing_swapped_head_q1 | texture_diff | -0.4942 ± 0.1871 | -7.1805 | 0.8843 | 0.7990 |

No iid row/block/seed inference; only 10 shape clusters; historical exposure disclosed; threshold and coverage findings descriptive only.
