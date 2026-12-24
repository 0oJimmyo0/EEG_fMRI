# A2-S7C-R Historical vs Corrected D4 Aggregate Tables

All values are development-only exploratory estimates. Corrected D4 uses frozen outer teachers evaluated on the outer-fold preprocessing coordinate system of the same inner source observations/pairs; all other conditions, teachers, grids, splits, seeds, budgets, estimands and multiplicity families are unchanged.

## 1. D4 selection/refit changes and D4 logit changes

| Part | Cases | LR changed | WD changed | Epochs changed | Any config changed | Mean inner-val MSE hist | Mean inner-val MSE corr | Max abs D4 logit diff | Cases with logit change | FULL/D1/D2/D3 unchanged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| a2s6b | 480 | 40 | 230 | 378 | 436 | 1.272045 | 0.853081 | 9.58144 | 475 | 480/480 |
| a2s7c | 840 | 7 | 56 | 538 | 555 | 0.766422 | 0.835364 | 16.4485 | 812 | 840/840 |

## 2. A2-S7C primary cell global counts (historical vs corrected D4)

| Metric | Historical | Corrected |
|---|---:|---:|
| strict_simultaneous_disagreement_cells | 12 | 12 |
| practical_both_cells | 12 | 12 |
| opposite_direction_cells | 0 | 0 |
| practical_positive_gap_cells | 47 | 47 |
| practical_negative_gap_cells | 0 | 0 |
| D4_practical_gap_reduction_cells | 7 | 7 |
| D4_practical_gap_increase_cells | 3 | 3 |

## 3. A2-S7C D4 primary cells (historical vs corrected)

| Task | Arch | L hist | L corr | G hist | G corr | G class hist | G class corr | L/U class hist | L/U class corr |
|---|---|---:|---:|---:|---:|---|---|---|---|
| comm_share | CONCAT | 0.00993 | 0.00989 | 0.24183 | 0.24179 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False | False/False |
| comm_share | RES | 0.00128 | 0.00128 | 0.00148 | 0.00148 | INCONCLUSIVE | INCONCLUSIVE | False/False | False/False |
| comm_share | LRTF | 0.05304 | 0.03585 | 0.71672 | 0.69953 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False | False/False |
| comm_share | MIF | 0.13266 | 0.11757 | 1.41359 | 1.39850 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False | False/False |
| comm_synergy | CONCAT | -0.00278 | -0.00533 | 0.02883 | 0.02628 | INCONCLUSIVE | INCONCLUSIVE | False/False | False/False |
| comm_synergy | RES | -0.00027 | -0.00034 | -0.00403 | -0.00410 | INCONCLUSIVE | INCONCLUSIVE | False/False | False/False |
| comm_synergy | LRTF | 0.02541 | 0.02496 | 0.09826 | 0.09782 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False | False/False |
| comm_synergy | MIF | 0.00226 | 0.00219 | 0.03961 | 0.03954 | INCONCLUSIVE | INCONCLUSIVE | False/False | False/False |
| mosi_lv | CONCAT | -0.00242 | -0.00066 | 0.02162 | 0.02338 | INCONCLUSIVE | INCONCLUSIVE | False/False | False/False |
| mosi_lv | RES | -0.00055 | -0.00147 | 0.00342 | 0.00250 | INCONCLUSIVE | INCONCLUSIVE | False/False | False/False |
| mosi_lv | LRTF | -0.01925 | -0.01818 | 0.03871 | 0.03978 | INCONCLUSIVE | INCONCLUSIVE | False/False | False/False |
| mosi_lv | MIF | 0.01020 | 0.00301 | 0.08073 | 0.07354 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False | False/False |
| mosi_la | CONCAT | -0.00193 | -0.00206 | 0.02174 | 0.02160 | INCONCLUSIVE | INCONCLUSIVE | False/False | False/False |
| mosi_la | RES | 0.00033 | 0.00026 | 0.00335 | 0.00328 | INCONCLUSIVE | INCONCLUSIVE | False/False | False/False |
| mosi_la | LRTF | 0.00564 | 0.00026 | 0.01362 | 0.00824 | INCONCLUSIVE | INCONCLUSIVE | False/False | False/False |
| mosi_la | MIF | 0.01545 | 0.01472 | 0.06606 | 0.06533 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False | False/False |
| enrico_sw | CONCAT | -0.00836 | -0.00735 | 0.12046 | 0.12147 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False | False/False |
| enrico_sw | RES | 0.00167 | 0.00167 | -0.00408 | -0.00408 | INCONCLUSIVE | INCONCLUSIVE | False/False | False/False |
| enrico_sw | LRTF | 0.06805 | 0.07166 | 0.39533 | 0.39894 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | True/True | True/True |
| enrico_sw | MIF | 0.01603 | 0.01289 | 0.45436 | 0.45122 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False | False/False |
| har_ag | CONCAT | -0.02941 | -0.02938 | 0.09951 | 0.09955 | INCONCLUSIVE | INCONCLUSIVE | False/False | False/False |
| har_ag | RES | 0.00086 | 0.00086 | 0.00312 | 0.00312 | INCONCLUSIVE | INCONCLUSIVE | False/False | False/False |
| har_ag | LRTF | 0.39467 | 0.39016 | 1.43577 | 1.43126 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | False/False | False/False |
| har_ag | MIF | 0.31508 | 0.31019 | 1.10932 | 1.10443 | PRACTICAL_POSITIVE_GAP | PRACTICAL_POSITIVE_GAP | True/True | True/True |

## 4. A2-S7C D4 contrast rows changed

| Task | Arch | Contrast | Delta NLL hist | Delta NLL corr | Decision hist | Decision corr |
|---|---|---|---:|---:|---|---|
| comm_share | CONCAT | D4_minus_D1 | 0.00031 | 0.00027 | INCONCLUSIVE | INCONCLUSIVE |
| comm_share | CONCAT | D4_minus_D2 | -0.00282 | -0.00285 | INCONCLUSIVE | INCONCLUSIVE |
| comm_share | CONCAT | D4_minus_D3 | -0.10630 | -0.10634 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| comm_share | LRTF | D4_minus_D1 | -0.10508 | -0.12227 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| comm_share | LRTF | D4_minus_D2 | -0.11723 | -0.13442 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| comm_share | LRTF | D4_minus_D3 | -0.13166 | -0.14885 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| comm_share | MIF | D4_minus_D1 | 0.02800 | 0.01291 | INCONCLUSIVE | INCONCLUSIVE |
| comm_share | MIF | D4_minus_D2 | 0.02383 | 0.00874 | INCONCLUSIVE | INCONCLUSIVE |
| comm_share | MIF | D4_minus_D3 | -0.28717 | -0.30226 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| comm_share | RES | D4_minus_D1 | -0.00217 | -0.00217 | INCONCLUSIVE | INCONCLUSIVE |
| comm_share | RES | D4_minus_D2 | -0.00268 | -0.00268 | INCONCLUSIVE | INCONCLUSIVE |
| comm_share | RES | D4_minus_D3 | -0.00999 | -0.00999 | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | CONCAT | D4_minus_D1 | -0.00269 | -0.00524 | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | CONCAT | D4_minus_D2 | -0.00245 | -0.00500 | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | CONCAT | D4_minus_D3 | 0.01390 | 0.01135 | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | LRTF | D4_minus_D1 | -0.00190 | -0.00235 | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | LRTF | D4_minus_D2 | -0.00399 | -0.00443 | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | LRTF | D4_minus_D3 | 0.00955 | 0.00911 | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | MIF | D4_minus_D1 | -0.00117 | -0.00124 | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | MIF | D4_minus_D2 | -0.00240 | -0.00247 | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | MIF | D4_minus_D3 | 0.00615 | 0.00608 | D4_PRACTICAL_GAP_INCREASE | D4_PRACTICAL_GAP_INCREASE |
| comm_synergy | RES | D4_minus_D1 | -0.00033 | -0.00040 | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | RES | D4_minus_D2 | -0.00032 | -0.00039 | INCONCLUSIVE | INCONCLUSIVE |
| comm_synergy | RES | D4_minus_D3 | 0.00322 | 0.00316 | INCONCLUSIVE | INCONCLUSIVE |
| enrico_sw | CONCAT | D4_minus_D1 | -0.00825 | -0.00724 | INCONCLUSIVE | INCONCLUSIVE |
| enrico_sw | CONCAT | D4_minus_D2 | -0.00734 | -0.00633 | INCONCLUSIVE | INCONCLUSIVE |
| enrico_sw | CONCAT | D4_minus_D3 | 0.00919 | 0.01020 | INCONCLUSIVE | INCONCLUSIVE |
| enrico_sw | LRTF | D4_minus_D1 | 0.05816 | 0.06177 | D4_PRACTICAL_GAP_INCREASE | D4_PRACTICAL_GAP_INCREASE |
| enrico_sw | LRTF | D4_minus_D2 | 0.05401 | 0.05761 | D4_PRACTICAL_GAP_INCREASE | D4_PRACTICAL_GAP_INCREASE |
| enrico_sw | LRTF | D4_minus_D3 | -0.02950 | -0.02590 | INCONCLUSIVE | INCONCLUSIVE |
| enrico_sw | MIF | D4_minus_D1 | 0.00943 | 0.00629 | INCONCLUSIVE | INCONCLUSIVE |
| enrico_sw | MIF | D4_minus_D2 | 0.00962 | 0.00648 | INCONCLUSIVE | INCONCLUSIVE |
| enrico_sw | MIF | D4_minus_D3 | -0.01758 | -0.02072 | INCONCLUSIVE | INCONCLUSIVE |
| enrico_sw | RES | D4_minus_D1 | 0.00120 | 0.00120 | INCONCLUSIVE | INCONCLUSIVE |
| enrico_sw | RES | D4_minus_D2 | 0.00122 | 0.00121 | INCONCLUSIVE | INCONCLUSIVE |
| enrico_sw | RES | D4_minus_D3 | 0.02746 | 0.02746 | INCONCLUSIVE | INCONCLUSIVE |
| har_ag | CONCAT | D4_minus_D1 | -0.03220 | -0.03216 | INCONCLUSIVE | INCONCLUSIVE |
| har_ag | CONCAT | D4_minus_D2 | -0.03111 | -0.03108 | INCONCLUSIVE | INCONCLUSIVE |
| har_ag | CONCAT | D4_minus_D3 | -0.04271 | -0.04268 | INCONCLUSIVE | INCONCLUSIVE |
| har_ag | LRTF | D4_minus_D1 | 0.19476 | 0.19025 | INCONCLUSIVE | INCONCLUSIVE |
| har_ag | LRTF | D4_minus_D2 | 0.17765 | 0.17314 | INCONCLUSIVE | INCONCLUSIVE |
| har_ag | LRTF | D4_minus_D3 | -0.70423 | -0.70874 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| har_ag | MIF | D4_minus_D1 | 0.17719 | 0.17230 | INCONCLUSIVE | INCONCLUSIVE |
| har_ag | MIF | D4_minus_D2 | 0.16493 | 0.16004 | INCONCLUSIVE | INCONCLUSIVE |
| har_ag | MIF | D4_minus_D3 | -0.45840 | -0.46330 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| har_ag | RES | D4_minus_D1 | -0.00175 | -0.00175 | INCONCLUSIVE | INCONCLUSIVE |
| har_ag | RES | D4_minus_D2 | -0.00173 | -0.00173 | INCONCLUSIVE | INCONCLUSIVE |
| har_ag | RES | D4_minus_D3 | -0.00952 | -0.00952 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | CONCAT | D4_minus_D1 | -0.00138 | -0.00152 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | CONCAT | D4_minus_D2 | -0.00125 | -0.00139 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | CONCAT | D4_minus_D3 | 0.00264 | 0.00251 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | LRTF | D4_minus_D1 | 0.01265 | 0.00727 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | LRTF | D4_minus_D2 | 0.00936 | 0.00398 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | LRTF | D4_minus_D3 | 0.00687 | 0.00149 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | MIF | D4_minus_D1 | 0.00785 | 0.00712 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | MIF | D4_minus_D2 | 0.00483 | 0.00410 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | MIF | D4_minus_D3 | 0.01983 | 0.01909 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | RES | D4_minus_D1 | 0.00033 | 0.00026 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | RES | D4_minus_D2 | 0.00037 | 0.00030 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | RES | D4_minus_D3 | 0.00856 | 0.00849 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | CONCAT | D4_minus_D1 | -0.00201 | -0.00024 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | CONCAT | D4_minus_D2 | -0.00232 | -0.00056 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | CONCAT | D4_minus_D3 | -0.00453 | -0.00276 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | LRTF | D4_minus_D1 | -0.00066 | 0.00042 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | LRTF | D4_minus_D2 | 0.00401 | 0.00508 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | LRTF | D4_minus_D3 | -0.00366 | -0.00259 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | MIF | D4_minus_D1 | 0.00706 | -0.00013 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | MIF | D4_minus_D2 | 0.00677 | -0.00042 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | MIF | D4_minus_D3 | 0.00940 | 0.00221 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | RES | D4_minus_D1 | -0.00056 | -0.00148 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | RES | D4_minus_D2 | -0.00055 | -0.00147 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | RES | D4_minus_D3 | 0.00012 | -0.00080 | INCONCLUSIVE | INCONCLUSIVE |

## 5. A2-S6B D4 contrast classification counts

| Dimension | Historical | Corrected |
|---|---|---|
| d32 | {'D1': {'cells': 12, 'practical_gap_reduction': 7, 'practical_gap_increase': 0, 'inconclusive': 5}, 'D3': {'cells': 12, 'practical_gap_reduction': 1, 'practical_gap_increase': 1, 'inconclusive': 10}} | {'D1': {'cells': 12, 'practical_gap_reduction': 8, 'practical_gap_increase': 0, 'inconclusive': 4}, 'D3': {'cells': 12, 'practical_gap_reduction': 3, 'practical_gap_increase': 0, 'inconclusive': 9}} |
| d8 | {'D1': {'cells': 12, 'practical_gap_reduction': 5, 'practical_gap_increase': 0, 'inconclusive': 7}, 'D3': {'cells': 12, 'practical_gap_reduction': 3, 'practical_gap_increase': 0, 'inconclusive': 9}} | {'D1': {'cells': 12, 'practical_gap_reduction': 4, 'practical_gap_increase': 0, 'inconclusive': 8}, 'D3': {'cells': 12, 'practical_gap_reduction': 3, 'practical_gap_increase': 0, 'inconclusive': 9}} |

### A2-S6B d32 D4 contrast changes

| Task | Arch | P | Delta hist | Delta corr | Decision hist | Decision corr |
|---|---|---|---:|---:|---|---|
| enrico_sw | CONCAT | D1 | -0.00744 | -0.00655 | INCONCLUSIVE | INCONCLUSIVE |
| enrico_sw | CONCAT | D3 | -0.01549 | -0.01460 | INCONCLUSIVE | INCONCLUSIVE |
| enrico_sw | LRTF | D1 | -0.26026 | -0.34951 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| enrico_sw | LRTF | D3 | 0.10958 | 0.02033 | D4_PRACTICAL_GAP_INCREASE | INCONCLUSIVE |
| enrico_sw | MIF | D1 | -0.32358 | -0.34868 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| enrico_sw | MIF | D3 | -0.00797 | -0.03307 | INCONCLUSIVE | D4_PRACTICAL_GAP_REDUCTION |
| har_ag | CONCAT | D1 | -0.01757 | -0.01762 | INCONCLUSIVE | INCONCLUSIVE |
| har_ag | CONCAT | D3 | -0.01238 | -0.01243 | INCONCLUSIVE | INCONCLUSIVE |
| har_ag | LRTF | D1 | -0.52409 | -0.53468 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| har_ag | LRTF | D3 | -0.04660 | -0.05719 | INCONCLUSIVE | D4_PRACTICAL_GAP_REDUCTION |
| har_ag | MIF | D1 | -0.69841 | -0.73476 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| har_ag | MIF | D3 | -0.15204 | -0.18839 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| mosi_la | CONCAT | D1 | -0.00703 | -0.00901 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | CONCAT | D3 | -0.00052 | -0.00250 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | LRTF | D1 | -0.01686 | -0.02191 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| mosi_la | LRTF | D3 | 0.00800 | 0.00295 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | MIF | D1 | -0.21739 | -0.20122 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| mosi_la | MIF | D3 | -0.01521 | 0.00096 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | CONCAT | D1 | -0.00700 | -0.00659 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | CONCAT | D3 | -0.00312 | -0.00270 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | LRTF | D1 | -0.01213 | -0.01379 | INCONCLUSIVE | D4_PRACTICAL_GAP_REDUCTION |
| mosi_lv | LRTF | D3 | 0.00267 | 0.00101 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | MIF | D1 | -0.17881 | -0.20803 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| mosi_lv | MIF | D3 | -0.02493 | -0.05416 | INCONCLUSIVE | INCONCLUSIVE |

### A2-S6B d8 D4 contrast changes

| Task | Arch | P | Delta hist | Delta corr | Decision hist | Decision corr |
|---|---|---|---:|---:|---|---|
| enrico_sw | CONCAT | D1 | -0.00284 | -0.00284 | INCONCLUSIVE | INCONCLUSIVE |
| enrico_sw | CONCAT | D3 | -0.02814 | -0.02813 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| enrico_sw | LRTF | D1 | -0.06488 | -0.05903 | D4_PRACTICAL_GAP_REDUCTION | INCONCLUSIVE |
| enrico_sw | LRTF | D3 | -0.01787 | -0.01202 | INCONCLUSIVE | INCONCLUSIVE |
| enrico_sw | MIF | D1 | -0.14156 | -0.13783 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| enrico_sw | MIF | D3 | -0.03551 | -0.03178 | INCONCLUSIVE | INCONCLUSIVE |
| har_ag | CONCAT | D1 | -0.00460 | -0.00459 | INCONCLUSIVE | INCONCLUSIVE |
| har_ag | CONCAT | D3 | -0.03160 | -0.03160 | INCONCLUSIVE | INCONCLUSIVE |
| har_ag | LRTF | D1 | -0.27668 | -0.28184 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| har_ag | LRTF | D3 | -0.15988 | -0.16504 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| har_ag | MIF | D1 | -0.22440 | -0.23170 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| har_ag | MIF | D3 | -0.13487 | -0.14217 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| mosi_la | CONCAT | D1 | 0.00081 | 0.00040 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | CONCAT | D3 | -0.00152 | -0.00194 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | LRTF | D1 | 0.00102 | 0.00154 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | LRTF | D3 | 0.00211 | 0.00263 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | MIF | D1 | -0.01295 | -0.01252 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_la | MIF | D3 | 0.00048 | 0.00091 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | CONCAT | D1 | -0.00130 | -0.00114 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | CONCAT | D3 | -0.00908 | -0.00893 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | LRTF | D1 | -0.00533 | -0.00434 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | LRTF | D3 | -0.00106 | -0.00007 | INCONCLUSIVE | INCONCLUSIVE |
| mosi_lv | MIF | D1 | -0.02573 | -0.02395 | D4_PRACTICAL_GAP_REDUCTION | D4_PRACTICAL_GAP_REDUCTION |
| mosi_lv | MIF | D3 | -0.00314 | -0.00136 | INCONCLUSIVE | INCONCLUSIVE |

## 6. A2-S7A corrected D4 references (historical vs corrected)

| A2-S7A output field | Historical rows | Corrected rows | Changed rows | Changed D4 rows | Changed non-D4 rows | Max numeric diff |
|---|---:|---:|---:|---:|---:|---:|
| A2S6A_B_G_rows_d32 | 20 | 20 | 0 | 0 | 0 | 0 |
| A2S6A_B_G_rows_d8_sensitivity | 20 | 20 | 0 | 0 | 0 | 0 |
| A2S6A_B_LU_rows_d32 | 40 | 40 | 0 | 0 | 0 | 0 |
| A2S6A_B_LU_rows_d8_sensitivity | 40 | 40 | 0 | 0 | 0 | 0 |
| ADD_control_rows | 64 | 64 | 0 | 0 | 0 | 0 |
| CCA_rows | 8 | 8 | 0 | 0 | 0 | 0 |
| G_rows_d32 | 64 | 64 | 0 | 0 | 0 | 0 |
| G_rows_d8_sensitivity | 64 | 64 | 0 | 0 | 0 | 0 |
| bilinear_sequential_contrast_rows_d32 | 48 | 48 | 0 | 0 | 0 | 0 |
| bilinear_sequential_contrast_rows_d8_sensitivity | 48 | 48 | 0 | 0 | 0 | 0 |
| condition_metrics_a2s6a_all | 64 | 64 | 0 | 0 | 0 | 0 |
| condition_metrics_a2s6b_all | 208 | 208 | 0 | 0 | 0 | 0 |
| condition_metrics_new_a2s6b_D2I_D2S | 32 | 32 | 0 | 0 | 0 | 0 |
| cross_pair_support_historical_rows | 160 | 160 | 0 | 0 | 0 | 0 |
| direct_D3_minus_D2_rows_d32 | 16 | 16 | 0 | 0 | 0 | 0 |
| direct_D3_minus_D2_rows_d8_sensitivity | 16 | 16 | 0 | 0 | 0 | 0 |
| initialization_sensitivity_rows | 128 | 128 | 0 | 0 | 0 | 0 |
| moment_cases | 280 | 280 | 0 | 0 | 0 | 0 |
| moment_decomposition_summary | 24 | 24 | 0 | 0 | 0 | 0 |
| primary_LU_rows_d32 | 128 | 128 | 0 | 0 | 0 | 0 |
| primary_LU_rows_d8_sensitivity | 128 | 128 | 0 | 0 | 0 | 0 |
| symmetric_attribution_component_rows_d32 | 16 | 16 | 0 | 0 | 0 | 0 |
| symmetric_attribution_component_rows_d8_sensitivity | 16 | 16 | 0 | 0 | 0 | 0 |
| teacher_quality_mechanism_rows | 32 | 32 | 0 | 0 | 0 | 0 |
