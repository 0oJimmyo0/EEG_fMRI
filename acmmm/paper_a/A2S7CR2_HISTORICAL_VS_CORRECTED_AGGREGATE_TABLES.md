# A2-S7C-R2 Historical vs Corrected CoMM Supervised and Projection Aggregate Tables

Exploratory development-only CoMM benchmark. Corrected R2 recomputes all 140 CoMM selection records and 420 outer models with modality-matched inner validation PCA, preserving unchanged architectures, grids, epochs policy, seeds, splits, optimization, budgets and S7C-R D4-v2 outer-coordinate teacher targets. Non-CoMM A2-S5 outputs are unchanged A2-S7CR artifacts.

## 1. Selection changes (same-platform corrected vs historical-buggy control; and corrected vs stored historical GPU)

| Arch | Records | Same-platform changed | U1 negative control | Historical-stored hp changed | Historical-stored epochs changed | Any change vs historical | Mean val NLL historical | Mean val NLL corrected | Mean abs val NLL diff |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| U1 | 20 | 0 | PASS 0/20 changed | 0 | 0 | 0 | 0.39369 | 0.39369 | 0.00000 |
| U2 | 20 | 20 | N/A | 13 | 19 | 19 | 1.10546 | 0.39390 | 0.71195 |
| ADD | 20 | 20 | N/A | 9 | 19 | 19 | 0.68555 | 0.31331 | 0.37333 |
| CONCAT | 20 | 20 | N/A | 10 | 19 | 19 | 0.82808 | 0.36412 | 0.46424 |
| RES | 20 | 20 | N/A | 11 | 18 | 18 | 0.68451 | 0.31241 | 0.37331 |
| LRTF | 20 | 20 | N/A | 7 | 20 | 20 | 0.97138 | 0.45900 | 0.51329 |
| MIF | 20 | 20 | N/A | 9 | 18 | 18 | 1.15477 | 0.93538 | 0.21954 |

## 2. CoMM prediction logit changes historical -> corrected R2 (420 cases)

| Condition | Cases | Max abs change | Mean abs change | Median case max change | Cases changed >1e-6 | Mean row-changed fraction |
|---|---:|---:|---:|---:|---:|---:|
| FULL | 420 | 281.414 | 2.1402 | 3.30608 | 379 | 0.95992 |
| D1 | 420 | 59.4472 | 1.84913 | 2.25227 | 372 | 0.95305 |
| D2 | 420 | 61.1469 | 1.87427 | 2.29224 | 372 | 0.95268 |
| D3 | 420 | 172.114 | 2.23534 | 1.80372 | 371 | 0.92718 |
| D4 | 420 | 201.024 | 2.22783 | 2.17201 | 416 | 0.99668 |

## 3. Global primary counts: historical A2-S7C -> R1 D4-v2 -> R2 CoMM-supervised+D4 corrected

| Metric | Historical A2-S7C | R1 corrected D4-v2 | R2 final |
|---|---:|---:|---:|
| primary_cells_total | 96 | 96 | 96 |
| strict_simultaneous_disagreement_cells | 12 | 12 | 16 |
| practical_both_cells | 12 | 12 | 16 |
| opposite_direction_cells | 0 | 0 | 0 |
| practical_positive_gap_cells | 47 | 47 | 47 |
| practical_negative_gap_cells | 0 | 0 | 0 |
| D4_contrast_cells | 72 | 72 | 72 |
| D4_practical_gap_reduction_cells | 7 | 7 | 7 |
| D4_practical_gap_increase_cells | 3 | 3 | 5 |

## 4. CoMM primary cells R1 -> R2 (32 cells)

| Task | Arch | P | L R1 | L R2 | U R1 | U R2 | G R1 | G R2 | G class R1 | G class R2 | L/U class R1 -> R2 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| comm_share | CONCAT | D1 | 0.00962 | -0.00259 | -0.23190 | -0.20814 | 0.24152 | 0.20555 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False -> False/False |
| comm_share | CONCAT | D2 | 0.01274 | -0.00060 | -0.23190 | -0.20814 | 0.24465 | 0.20754 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False -> False/False |
| comm_share | CONCAT | D3 | 0.11623 | 0.19206 | -0.23190 | -0.20814 | 0.34813 | 0.40020 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | True/True -> True/True |
| comm_share | CONCAT | D4 | 0.00989 | 0.01229 | -0.23190 | -0.20814 | 0.24179 | 0.22043 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False -> False/False |
| comm_share | RES | D1 | 0.00346 | -0.00121 | -0.00019 | -0.00575 | 0.00365 | 0.00455 | INCONCLUSIVE | INCONCLUSIVE | False/False -> False/False |
| comm_share | RES | D2 | 0.00397 | -0.00124 | -0.00019 | -0.00575 | 0.00416 | 0.00452 | INCONCLUSIVE | INCONCLUSIVE | False/False -> False/False |
| comm_share | RES | D3 | 0.01128 | -0.00017 | -0.00019 | -0.00575 | 0.01147 | 0.00558 | INCONCLUSIVE | INCONCLUSIVE | False/False -> False/False |
| comm_share | RES | D4 | 0.00128 | -0.00203 | -0.00019 | -0.00575 | 0.00148 | 0.00373 | INCONCLUSIVE | INCONCLUSIVE | False/False -> False/False |
| comm_share | LRTF | D1 | 0.15813 | 1.29833 | -0.66368 | -0.52871 | 0.82180 | 1.82704 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | True/True -> True/True |
| comm_share | LRTF | D2 | 0.17028 | 1.39481 | -0.66368 | -0.52871 | 0.83395 | 1.92352 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | True/True -> True/True |
| comm_share | LRTF | D3 | 0.18470 | 0.66683 | -0.66368 | -0.52871 | 0.84837 | 1.19554 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False -> True/True |
| comm_share | LRTF | D4 | 0.03585 | 0.23349 | -0.66368 | -0.52871 | 0.69953 | 0.76220 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False -> True/True |
| comm_share | MIF | D1 | 0.10466 | 0.25660 | -1.28093 | -1.31115 | 1.38559 | 1.56775 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | True/True -> True/True |
| comm_share | MIF | D2 | 0.10883 | 0.25600 | -1.28093 | -1.31115 | 1.38975 | 1.56715 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | True/True -> True/True |
| comm_share | MIF | D3 | 0.41983 | 2.13712 | -1.28093 | -1.31115 | 1.70076 | 3.44827 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False -> True/True |
| comm_share | MIF | D4 | 0.11757 | 0.70683 | -1.28093 | -1.31115 | 1.39850 | 2.01798 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False -> True/True |
| comm_synergy | CONCAT | D1 | -0.00009 | -0.00001 | -0.03161 | -0.04232 | 0.03152 | 0.04231 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False -> False/False |
| comm_synergy | CONCAT | D2 | -0.00032 | -0.00027 | -0.03161 | -0.04232 | 0.03129 | 0.04205 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False -> False/False |
| comm_synergy | CONCAT | D3 | -0.01668 | -0.01756 | -0.03161 | -0.04232 | 0.01493 | 0.02477 | INCONCLUSIVE | INCONCLUSIVE | False/False -> False/False |
| comm_synergy | CONCAT | D4 | -0.00533 | -0.00543 | -0.03161 | -0.04232 | 0.02628 | 0.03690 | INCONCLUSIVE | INCONCLUSIVE | False/False -> False/False |
| comm_synergy | RES | D1 | 0.00005 | 0.00006 | 0.00375 | -0.00175 | -0.00370 | 0.00182 | INCONCLUSIVE | INCONCLUSIVE | False/False -> False/False |
| comm_synergy | RES | D2 | 0.00005 | 0.00005 | 0.00375 | -0.00175 | -0.00371 | 0.00181 | INCONCLUSIVE | INCONCLUSIVE | False/False -> False/False |
| comm_synergy | RES | D3 | -0.00350 | -0.00373 | 0.00375 | -0.00175 | -0.00725 | -0.00197 | INCONCLUSIVE | INCONCLUSIVE | False/False -> False/False |
| comm_synergy | RES | D4 | -0.00034 | -0.00036 | 0.00375 | -0.00175 | -0.00410 | 0.00140 | INCONCLUSIVE | INCONCLUSIVE | False/False -> False/False |
| comm_synergy | LRTF | D1 | 0.02731 | 0.05153 | -0.07286 | -0.03327 | 0.10017 | 0.08479 | PRACTICAL_POSITIVE_GAP | INCONCLUSIVE | False/False -> False/False |
| comm_synergy | LRTF | D2 | 0.02939 | 0.05243 | -0.07286 | -0.03327 | 0.10225 | 0.08570 | PRACTICAL_POSITIVE_GAP | INCONCLUSIVE | False/False -> False/False |
| comm_synergy | LRTF | D3 | 0.01586 | -0.01481 | -0.07286 | -0.03327 | 0.08872 | 0.01846 | PRACTICAL_POSITIVE_GAP | INCONCLUSIVE | False/False -> False/False |
| comm_synergy | LRTF | D4 | 0.02496 | 0.00293 | -0.07286 | -0.03327 | 0.09782 | 0.03620 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False -> False/False |
| comm_synergy | MIF | D1 | 0.00343 | 0.00359 | -0.03735 | -0.04142 | 0.04078 | 0.04501 | INCONCLUSIVE | PRACTICAL_POSITIVE_GAP | False/False -> False/False |
| comm_synergy | MIF | D2 | 0.00466 | 0.00525 | -0.03735 | -0.04142 | 0.04201 | 0.04667 | INCONCLUSIVE | PRACTICAL_POSITIVE_GAP | False/False -> False/False |
| comm_synergy | MIF | D3 | -0.00389 | -0.00276 | -0.03735 | -0.04142 | 0.03346 | 0.03866 | INCONCLUSIVE | INCONCLUSIVE | False/False -> False/False |
| comm_synergy | MIF | D4 | 0.00219 | 0.00229 | -0.03735 | -0.04142 | 0.03954 | 0.04370 | INCONCLUSIVE | PRACTICAL_POSITIVE_GAP | False/False -> False/False |

## 5. CoMM D4 contrast rows R2

| Task | Arch | Contrast | Mean R1 | Mean R2 | R2 adjusted CI | Class R1 | Class R2 |
|---|---|---|---:|---:|---|---|---|
| comm_share | CONCAT | D4_minus_D1 | 0.00027 | 0.01488 | [-0.03200,0.06176] | INCONCLUSIVE | INCONCLUSIVE |
| comm_share | CONCAT | D4_minus_D2 | -0.00285 | 0.01289 | [-0.03617,0.06194] | INCONCLUSIVE | INCONCLUSIVE |
| comm_share | CONCAT | D4_minus_D3 | -0.10634 | -0.17977 | [-0.26468,-0.09486] | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| comm_share | LRTF | D4_minus_D1 | -0.12227 | -1.06484 | [-1.71719,-0.41248] | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| comm_share | LRTF | D4_minus_D2 | -0.13442 | -1.16132 | [-1.76723,-0.55540] | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| comm_share | LRTF | D4_minus_D3 | -0.14885 | -0.43334 | [-0.58132,-0.28536] | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| comm_share | MIF | D4_minus_D1 | 0.01291 | 0.45023 | [0.13425,0.76621] | INCONCLUSIVE | D4_PRACTICAL_GAP_INCREASE |
| comm_share | MIF | D4_minus_D2 | 0.00874 | 0.45083 | [0.10000,0.80166] | INCONCLUSIVE | D4_PRACTICAL_GAP_INCREASE |
| comm_share | MIF | D4_minus_D3 | -0.30226 | -1.43029 | [-2.17490,-0.68569] | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| comm_share | RES | D4_minus_D1 | -0.00217 | -0.00082 | [-0.01498,0.01334] | INCONCLUSIVE | INCONCLUSIVE |
| comm_share | RES | D4_minus_D2 | -0.00268 | -0.00079 | [-0.01462,0.01304] | INCONCLUSIVE | INCONCLUSIVE |
| comm_share | RES | D4_minus_D3 | -0.00999 | -0.00186 | [-0.03705,0.03334] | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | CONCAT | D4_minus_D1 | -0.00524 | -0.00542 | [-0.01910,0.00826] | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | CONCAT | D4_minus_D2 | -0.00500 | -0.00515 | [-0.01790,0.00760] | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | CONCAT | D4_minus_D3 | 0.01135 | 0.01213 | [-0.00218,0.02644] | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | LRTF | D4_minus_D1 | -0.00235 | -0.04860 | [-0.13884,0.04164] | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | LRTF | D4_minus_D2 | -0.00443 | -0.04951 | [-0.14630,0.04729] | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | LRTF | D4_minus_D3 | 0.00911 | 0.01773 | [0.00247,0.03300] | INCONCLUSIVE | D4_PRACTICAL_GAP_INCREASE |
| comm_synergy | MIF | D4_minus_D1 | -0.00124 | -0.00130 | [-0.00871,0.00610] | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | MIF | D4_minus_D2 | -0.00247 | -0.00296 | [-0.00951,0.00359] | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | MIF | D4_minus_D3 | 0.00608 | 0.00505 | [-0.00246,0.01256] | D4_PRACTICAL_GAP_INCREASE | INCONCLUSIVE |
| comm_synergy | RES | D4_minus_D1 | -0.00040 | -0.00042 | [-0.00109,0.00026] | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | RES | D4_minus_D2 | -0.00039 | -0.00041 | [-0.00107,0.00025] | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | RES | D4_minus_D3 | 0.00316 | 0.00337 | [-0.00232,0.00906] | INCONCLUSIVE | INCONCLUSIVE |

## 6. CoMM KL decomposition R2

| Task | Arch | P | KL R1 | KL R2 | Alignment R1 | Alignment R2 | KL>0 | Align<0 |
|---|---|---|---:|---:|---:|---:|---|---|
| comm_share | ADD | D1 | 0.00000 | 0.00000 | -0.00000 | 0.00000 | True | False |
| comm_share | ADD | D2 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | True | False |
| comm_share | ADD | D3 | 0.07542 | 0.12077 | -0.06491 | -0.12242 | True | True |
| comm_share | ADD | D4 | 0.00027 | 0.00323 | 0.00052 | 0.00041 | True | False |
| comm_share | CONCAT | D1 | 0.01026 | 0.01933 | -0.00064 | -0.02192 | True | True |
| comm_share | CONCAT | D2 | 0.01064 | 0.01920 | 0.00211 | -0.01979 | True | True |
| comm_share | CONCAT | D3 | 0.11609 | 0.27126 | 0.00013 | -0.07920 | True | True |
| comm_share | CONCAT | D4 | 0.03244 | 0.08677 | -0.02255 | -0.07448 | True | True |
| comm_share | LRTF | D1 | 0.20138 | 1.29803 | -0.04325 | 0.00030 | True | False |
| comm_share | LRTF | D2 | 0.21679 | 1.36776 | -0.04651 | 0.02705 | True | False |
| comm_share | LRTF | D3 | 0.35363 | 0.98652 | -0.16893 | -0.31969 | True | True |
| comm_share | LRTF | D4 | 0.20961 | 0.61791 | -0.17375 | -0.38441 | True | True |
| comm_share | MIF | D1 | 0.09850 | 0.25332 | 0.00616 | 0.00328 | True | False |
| comm_share | MIF | D2 | 0.10113 | 0.25173 | 0.00770 | 0.00427 | True | False |
| comm_share | MIF | D3 | 0.40759 | 1.95051 | 0.01224 | 0.18660 | True | False |
| comm_share | MIF | D4 | 0.16014 | 0.71399 | -0.04257 | -0.00717 | True | True |
| comm_share | RES | D1 | 0.00061 | 0.00170 | 0.00285 | -0.00291 | True | True |
| comm_share | RES | D2 | 0.00067 | 0.00185 | 0.00330 | -0.00309 | True | True |
| comm_share | RES | D3 | 0.07610 | 0.13261 | -0.06483 | -0.13278 | True | True |
| comm_share | RES | D4 | 0.00151 | 0.01117 | -0.00023 | -0.01320 | True | True |
| comm_share | U1 | D1 | 0.00000 | 0.00000 | -0.00000 | -0.00000 | True | True |
| comm_share | U1 | D2 | 0.00000 | 0.00000 | -0.00000 | -0.00000 | True | True |
| comm_share | U1 | D3 | 0.15912 | 0.15912 | -0.21044 | -0.21044 | True | True |
| comm_share | U1 | D4 | 0.05688 | 0.05688 | -0.09881 | -0.09881 | True | True |
| comm_share | U2 | D1 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | True | False |
| comm_share | U2 | D2 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | True | False |
| comm_share | U2 | D3 | 0.04177 | 0.14066 | -0.05737 | -0.19713 | True | True |
| comm_share | U2 | D4 | 0.00701 | 0.05403 | -0.01088 | -0.08107 | True | True |
| comm_synergy | ADD | D1 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | True | False |
| comm_synergy | ADD | D2 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | True | False |
| comm_synergy | ADD | D3 | 0.00781 | 0.00813 | -0.01176 | -0.01340 | True | True |
| comm_synergy | ADD | D4 | 0.00014 | 0.00018 | -0.00064 | -0.00088 | True | True |
| comm_synergy | CONCAT | D1 | 0.00804 | 0.00845 | -0.00813 | -0.00846 | True | True |
| comm_synergy | CONCAT | D2 | 0.00803 | 0.00843 | -0.00836 | -0.00871 | True | True |
| comm_synergy | CONCAT | D3 | 0.02844 | 0.02958 | -0.04512 | -0.04714 | True | True |
| comm_synergy | CONCAT | D4 | 0.01545 | 0.01603 | -0.02078 | -0.02145 | True | True |
| comm_synergy | LRTF | D1 | 0.04398 | 0.04219 | -0.01667 | 0.00934 | True | False |
| comm_synergy | LRTF | D2 | 0.04461 | 0.04194 | -0.01522 | 0.01049 | True | False |
| comm_synergy | LRTF | D3 | 0.06823 | 0.04340 | -0.05237 | -0.05820 | True | True |
| comm_synergy | LRTF | D4 | 0.05103 | 0.02037 | -0.02606 | -0.01744 | True | True |
| comm_synergy | MIF | D1 | 0.01062 | 0.01270 | -0.00718 | -0.00912 | True | True |
| comm_synergy | MIF | D2 | 0.01093 | 0.01318 | -0.00626 | -0.00793 | True | True |
| comm_synergy | MIF | D3 | 0.01698 | 0.02086 | -0.02087 | -0.02362 | True | True |
| comm_synergy | MIF | D4 | 0.01160 | 0.01395 | -0.00940 | -0.01166 | True | True |
| comm_synergy | RES | D1 | 0.00000 | 0.00000 | 0.00005 | 0.00006 | True | False |
| comm_synergy | RES | D2 | 0.00000 | 0.00000 | 0.00004 | 0.00005 | True | False |
| comm_synergy | RES | D3 | 0.00721 | 0.00723 | -0.01070 | -0.01095 | True | True |
| comm_synergy | RES | D4 | 0.00013 | 0.00014 | -0.00047 | -0.00050 | True | True |
| comm_synergy | U1 | D1 | 0.00000 | 0.00000 | -0.00000 | -0.00000 | True | True |
| comm_synergy | U1 | D2 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | True | False |
| comm_synergy | U1 | D3 | 0.01752 | 0.01752 | -0.03182 | -0.03182 | True | True |
| comm_synergy | U1 | D4 | 0.00156 | 0.00156 | -0.00391 | -0.00391 | True | True |
| comm_synergy | U2 | D1 | 0.00000 | 0.00000 | -0.00000 | -0.00000 | True | True |
| comm_synergy | U2 | D2 | 0.00000 | 0.00000 | -0.00000 | 0.00000 | True | False |
| comm_synergy | U2 | D3 | 0.01749 | 0.01873 | -0.03081 | -0.03410 | True | True |
| comm_synergy | U2 | D4 | 0.00392 | 0.00403 | -0.00688 | -0.00760 | True | True |

## 7. CoMM teacher-quality flags R1 -> R2

| Task | Arch | Competitive R1 | Competitive R2 | Unstable R1 | Unstable R2 | Frac competitive R2 | Frac unstable R2 |
|---|---|---:|---:|---:|---:|---:|---:|
| comm_share | ADD | 10 | 10 | 10 | 9 | 1.0000 | 0.9000 |
| comm_share | CONCAT | 0 | 0 | 10 | 10 | 0.0000 | 1.0000 |
| comm_share | LRTF | 0 | 0 | 10 | 10 | 0.0000 | 1.0000 |
| comm_share | MIF | 0 | 0 | 10 | 10 | 0.0000 | 1.0000 |
| comm_share | RES | 4 | 6 | 10 | 9 | 0.6000 | 0.9000 |
| comm_share | U1 | 10 | 0 | 10 | 10 | 0.0000 | 1.0000 |
| comm_share | U2 | 0 | 0 | 10 | 10 | 0.0000 | 1.0000 |
| comm_synergy | ADD | 10 | 10 | 10 | 10 | 1.0000 | 1.0000 |
| comm_synergy | CONCAT | 0 | 0 | 8 | 8 | 0.0000 | 0.8000 |
| comm_synergy | LRTF | 0 | 0 | 10 | 10 | 0.0000 | 1.0000 |
| comm_synergy | MIF | 2 | 5 | 10 | 9 | 0.5000 | 0.9000 |
| comm_synergy | RES | 10 | 10 | 10 | 10 | 1.0000 | 1.0000 |
| comm_synergy | U1 | 0 | 0 | 10 | 10 | 0.0000 | 1.0000 |
| comm_synergy | U2 | 0 | 0 | 10 | 10 | 0.0000 | 1.0000 |

## 8. Non-CoMM invariance R1 -> R2

| Check | Max abs change |
|---|---:|
| non_CoMM_changed_case_coef_D3_or_other | 0 |
| non_CoMM_cell_max_abs_change | 0 |
| non_CoMM_d4_contrast_max_abs_change | 0 |
| non_CoMM_metric_max_abs_change | 0 |
| non_CoMM_KL_max_abs_change | 0 |
| non_CoMM_teacher_quality_max_abs_change | 0 |
| non_CoMM_strata_max_abs_change | 0 |
| all_non_CoMM_unchanged | 1 |
