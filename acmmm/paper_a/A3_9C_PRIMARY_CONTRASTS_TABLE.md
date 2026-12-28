# A3-9C Primary Fixed-Budget FUSE2 Contrasts
**Status:** `A3_9C_ANALYSIS_VERIFIED` / `A3_9C_VERIFY_VERIFIED`  
**Design:** primary `unrestricted_intensity_slot_sentence`; fixed-budget FUSE2 epoch-20 raw logits; evaluation `development_assess`; equal-block; G=14 evaluation speakers; delete-one-speaker jackknife t with df=G-1=13; Holm-3 one-sided.
Definitions: H1 `DS(0)-DS(1)>0`; H2 `UE(0.5)-[UE(0)+UE(1)]/2>0`; H3 `UE(0.5)>0`. DS_raw from raw state means; UE=ln2-NLL_E block-equal. Primary inferential statistic uses full seed-averaged block contrast / delete-one-speaker jackknife SE; bias-corrected jackknife estimate also reported.

## Primary design — inferential summary (Holm-3 one-sided alpha 0.05)
| Hypothesis | Effect (full) | Jackknife SE | t (df=13) | raw one-sided p | Holm p | Reject Holm 0.05 | Bias-corrected jackknife effect | LOO range | Seed min–max | Positive blocks |
|---|---:|---:|---:|---:|---:|---|---:|---|---|---:|
| H1 | 0.003567 | 0.130010 | 0.0274 | 0.489264 | 0.978527 | False | -0.001765 | [-0.057832, 0.066457] | [-0.108497, 0.054699] | 33/72 |
| H2 | 0.007581 | 0.013092 | 0.5790 | 0.286227 | 0.858682 | False | 0.007110 | [0.000656, 0.015159] | [-0.026939, 0.044744] | 34/72 |
| H3 | -0.911209 | 0.103588 | -8.7965 | 1.000000 | 1.000000 | False | -0.909248 | [-0.951397, -0.843090] | [-0.963462, -0.835544] | 6/72 |

### Per-seed paired effects (seed mean over evaluation blocks)

| Seed | H1 | H2 | H3 |
|---:|---:|---:|---:|
| 42 | 0.054699 | -0.003921 | -0.877142 |
| 1027 | 0.042467 | 0.001444 | -0.939585 |
| 3407 | -0.008172 | -0.026939 | -0.963462 |
| 67 | 0.037340 | 0.044744 | -0.940313 |
| 666 | -0.108497 | 0.022576 | -0.835544 |

### Leave-one-speaker-out ranges (speaker indices anonymized 1..14; full values in receipt/private)

| Hypothesis | LOO min (speaker idx) | LOO max (speaker idx) | LOO range | LOO values |
|---|---:|---:|---:|---|
| H1 | -0.057832 (11) | 0.066457 (8) | 0.124289 | 0.0424, -0.0430, 0.0280, 0.0128, -0.0093, 0.0088, -0.0318, 0.0665, 0.0077, 0.0073, -0.0578, -0.0285, -0.0096, 0.0622 |
| H2 | 0.000656 (7) | 0.015159 (1) | 0.014502 | 0.0152, 0.0108, 0.0076, 0.0068, 0.0102, 0.0012, 0.0007, 0.0079, 0.0101, 0.0056, 0.0075, 0.0087, 0.0051, 0.0094 |
| H3 | -0.951397 (11) | -0.843090 (2) | 0.108306 | -0.8946, -0.8431, -0.9396, -0.9134, -0.8682, -0.9290, -0.9251, -0.9172, -0.9029, -0.9359, -0.9514, -0.9313, -0.9212, -0.8861 |

Interpretation boundaries: none of H1/H2/H3 has Holm-adjusted one-sided p<0.05; H3 point estimate is strongly negative (fixed 20-epoch FUSE2 overfits/overconfidently miscalibrated). Small G=14 and dyadic/block dependence; rows, blocks and seeds are not treated as independent population units; LOO and seed ranges reported. Paired block-level values (seed-averaged) are in `A3_9C_PRIMARY_BLOCK_CONTRASTS.csv`; full per-seed block values are in the private analysis artifact.

## Sensitivity design — descriptive contrasts only (no primary inference/Holm claim)
| Hypothesis | Effect (full) | Jackknife SE | t (df=13) | raw one-sided p | Reject Holm 0.05 | Bias-corrected effect | LOO range | Seed min–max | Positive blocks |
|---|---:|---:|---:|---:|---|---:|---|---|---:|
| H1 | 0.022062 | 0.093913 | 0.2349 | 0.408966 | False | 0.024497 | [-0.021697, 0.073869] | [-0.026558, 0.069540] | 30/58 |
| H2 | -0.003095 | 0.013907 | -0.2226 | 0.586332 | False | -0.003707 | [-0.009477, 0.005857] | [-0.051103, 0.025832] | 25/58 |
| H3 | -0.636932 | 0.111118 | -5.7320 | 0.999965 | False | -0.637960 | [-0.688518, -0.583841] | [-0.754356, -0.573983] | 6/58 |
