# ICME-R20C Manuscript-Ready Tables (public-safe; retrospective, outcome-informed)

**Scope note.** All R20C analyses are retrospective and outcome-informed on existing authorized artifacts; P6-B1 uses N3/N6/N9, P6-C uses only N3/N9 (N6 unavailable), and ds007216 30 CV seeds are separate from historical/seed and nested `0/9` counts. Paired-t CIs and sign-flip p values are descriptive, not confirmatory or FWER-adjusted.

## Table 1. P6-B1 eligible all-allocation-useful readout pairs (8 pairs, 4 base configurations; B1440)

| Pair | Focus A-C | Pref X / Pref Y | G39 X | G39 Y | DeltaG X-Y [95% t-CI] | p_sf | Boot pref X/Y (N9 rate) | Boot disagree | Max regret | LOO rev | LOFO rev |
|---|---|---|---:|---:|---|---:|---|---:|---:|---:|---:|
| F1_bridge26 A-C | True | N9/N6 | +0.016325 | +0.003754 | +0.012572 [+0.003110, +0.022033] | 0.0156 | 1.000/0.126 | 0.874 | 0.677% | 0/12 | 0/4 |
| F2_bridge26 A-C | True | N9/N6 | +0.016780 | +0.001450 | +0.015330 [+0.006794, +0.023866] | 0.0015 | 1.000/0.263 | 0.737 | 0.672% | 0/12 | 0/4 |
| F1_ordered A-C | True | N9/N6 | +0.012480 | +0.002309 | +0.010171 [-0.007827, +0.028169] | 0.2524 | 0.697/0.048 | 0.657 | 0.261% | 0/12 | 0/4 |
| F2_ordered A-C | True | N9/N6 | +0.018117 | +0.001321 | +0.016796 [+0.004078, +0.029513] | 0.0068 | 1.000/0.171 | 0.829 | 0.773% | 0/12 | 0/4 |
| F1_ordered A-H | False | N9/N9 | +0.012480 | +0.012480 | +0.000000 [+0.000000, +0.000000] | 1.0000 | 0.697/0.697 | 0.000 | 0.000% | 0/12 | 0/4 |
| F1_ordered C-H | False | N6/N9 | +0.002309 | +0.012480 | -0.010171 [-0.028169, +0.007827] | 0.2524 | 0.048/0.697 | 0.657 | 0.261% | 0/12 | 0/4 |
| F2_ordered A-H | False | N9/N9 | +0.018117 | +0.018117 | +0.000000 [+0.000000, +0.000000] | 1.0000 | 1.000/1.000 | 0.000 | 0.000% | 0/12 | 0/4 |
| F2_ordered C-H | False | N6/N9 | +0.001321 | +0.018117 | -0.016796 [-0.029513, -0.004078] | 0.0068 | 0.171/1.000 | 0.829 | 0.773% | 0/12 | 0/4 |

G39 = NMSE(N3)−NMSE(N9) (positive favors N9); DeltaG = G39_armX−G39_armY; LOO/LOFO rev = subset sign reversals for DeltaG; regret = max directional relative regret. A-H/C-H are nested-grid sensitivity, not independent replications.

## Table 2. P6-C five useful B720 random A-C reversals (two-endpoint scope N3/N9; N6 unavailable)

| Variant | Arms | Pref X / Pref Y | G39 A | G39 C | DeltaG A-C [95% t-CI] | p_sf | Boot disagree | Max regret | LOO rev | LOFO rev |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| F1_random_seed11 | A-C | N9/N3 | +0.005421 | -0.001749 | +0.007170 [+0.002383, +0.011957] | 0.0029 | 0.999 | 0.553% | 0/12 | 0/4 |
| F2_random_seed11 | A-C | N9/N3 | +0.000342 | -0.003147 | +0.003489 [-0.003568, +0.010546] | 0.3145 | 0.557 | 0.319% | 0/12 | 0/4 |
| F2_random_seed137 | A-C | N9/N3 | +0.001429 | -0.003112 | +0.004541 [-0.003950, +0.013031] | 0.2598 | 0.682 | 0.318% | 0/12 | 0/4 |
| F2_random_seed47 | A-C | N9/N3 | +0.005231 | -0.002716 | +0.007947 [-0.000231, +0.016125] | 0.0410 | 0.977 | 0.537% | 0/12 | 0/4 |
| F2_random_seed89 | A-C | N9/N3 | +0.004035 | -0.002809 | +0.006844 [+0.002450, +0.011238] | 0.0039 | 0.998 | 0.413% | 0/12 | 0/4 |

Exactly five of 19 all-allocation-useful P6-C pairs are strict useful reversals; all five are random B720 A-vs-C; all are outcome-selected and descriptive only.

## Table 2b. P6-C matched random/pretrained macro blocks (5 random seeds averaged within participant; N3/N9 only)

| Block | Pretrained / Randombar pref | G39 pretrained | G39 randombar | J_macro [95% t-CI] | p_sf | Seed G rand min..max | LOO rev | LOFO rev |
|---|---|---:|---:|---|---:|---|---:|---:|
| F1 arm A B720 | N3/N9 | -0.002254 | +0.002018 | -0.004272 [-0.013287, +0.004743] | 0.3696 | -0.00005..+0.00542 | 0/12 | 0/4 |
| F1 arm A B1440 | N9/N9 | +0.012480 | +0.013521 | -0.001041 [-0.016733, +0.014651] | 0.8984 | +0.01205..+0.01543 | 3/12 | 2/4 |
| F1 arm C B720 | N3/N3 | -0.005060 | -0.002320 | -0.002740 [-0.004942, -0.000538] | 0.0210 | -0.00281..-0.00175 | 0/12 | 0/4 |
| F1 arm C B1440 | N9/N9 | +0.002309 | +0.003108 | -0.000798 [-0.003036, +0.001440] | 0.4800 | +0.00173..+0.00568 | 0/12 | 0/4 |
| F2 arm A B720 | N9/N9 | +0.000708 | +0.001687 | -0.000978 [-0.011080, +0.009123] | 0.8340 | -0.00260..+0.00523 | 2/12 | 1/4 |
| F2 arm A B1440 | N9/N9 | +0.018117 | +0.015156 | +0.002960 [-0.003271, +0.009192] | 0.3286 | +0.00890..+0.02208 | 0/12 | 0/4 |
| F2 arm C B720 | N3/N3 | -0.003949 | -0.003152 | -0.000798 [-0.002665, +0.001070] | 0.3657 | -0.00397..-0.00272 | 0/12 | 0/4 |
| F2 arm C B1440 | N9/N9 | +0.001321 | +0.001775 | -0.000454 [-0.002001, +0.001094] | 0.5762 | +0.00055..+0.00250 | 1/12 | 1/4 |

J = G39_pretrained − G39_randombar; seed range/SD and leave-one-seed-out J are reported in CSV. P6-C has no N6/B360; two-endpoint scope is not comparable to P6-B1 three-label preferences.

## Table 3. ds007216 30 expanded CV-only seeds: participant-averaged pairwise contrasts, uncertainty, winners, historical comparison

| Quantity | New 30 seeds | Historical seed 20261222 |
|---|---:|---:|
| Full preference counts N3/N6/N9 | 0/25/5 | 0/0/1 (N9) |
| Pairwise N6-vs-N9 winners N6/N9 | 25/5 | 0/1 |
| Pairwise N3-vs-N6 winners N3/N6 | 1/29 | 1/0 |
| d69=N6−N9 mean (SD across 30 seeds) | -0.00154897 (SD 0.00184; range -0.004996..+0.003143) | +0.00089982 |
| d36=N3−N6 mean (SD across 30 seeds) | +0.00181140 (SD 0.00113; range -0.000925..+0.003522) | +0.00128567 |
| Full preference margin mean (SD; range) | 0.00160662 (SD 0.000847; 0.000268..0.003462) | 0.00089982 |
| Conditional bootstrap N9 pref rate median (range) | 0.000 (0.000..1.000) | 0.9128 |

Conditional bootstrap (10,000 resamples of 13 participants, seed 20261222, shared matrix) is conditional on each fixed CV seed/design; across-seed SD/range and winner frequencies quantify seed variability separately. Existing CV-only 3 seeds and nested 0/9 remain separate; cumulative 33 is descriptive only.

## Table 4. Eligibility, duplicates, PCA and denominator reconciliation (verified)

| Check | Value |
|---|---|
| P6 condition rows (P6-B1/P6-C/P6-D) | 432/96/28 = 556 |
| Unique nonduplicate / duplicate rows | 540 / 16 |
| Useful all / useful unique | 241 / 228 |
| PCA conditions / trajectories / pairs / all-useful trajectories | 108 / 36 / 0 / 4 |
| P6-B1 eligible pairs / P6-C matched seed comps / macro blocks | 8 / 40 / 8 |
| P6-C all-useful pairs / useful strict reversals | 19 / 5 |
| Shared participants/scans/folds | 12 / 15 / 4 (9 fit, 3 held each; pairwise training overlap 6/9) |

