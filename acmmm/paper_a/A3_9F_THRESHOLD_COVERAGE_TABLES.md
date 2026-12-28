# A3-9F Threshold Crossings and Represented/Unrepresented Evaluation Shapes (Descriptive)
**Status:** `A3_9F_ANALYSIS_VERIFIED`; no interpolation or forced monotonicity; all findings descriptive.

## First observed and first sustained threshold crossings on sampled grid k=[1,2,5,10,20,50,100,170]

| Unit | Target | Direction | Threshold | First observed k | First sustained k |
|---|---|---|---:|---:|---:|
| target_direction_pooled | color_diff | up | 0.90 | 100 | 100 |
| target_direction_pooled | color_diff | up | 0.95 | 170 | 170 |
| target_direction_pooled | color_diff | down | 0.90 | 50 | 50 |
| target_direction_pooled | color_diff | down | 0.95 | 100 | 100 |
| target_direction_pooled | texture_diff | up | 0.90 | 170 | 170 |
| target_direction_pooled | texture_diff | up | 0.95 | None | None |
| target_direction_pooled | texture_diff | down | 0.90 | 50 | 50 |
| target_direction_pooled | texture_diff | down | 0.95 | 170 | 170 |
| M_overall_pooled | both | both | 0.90 | 100 | 100 |
| M_overall_pooled | both | both | 0.95 | 170 | 170 |

Per-seed/assignment crossing rows are in `A3_9F_THRESHOLD_CROSSINGS.csv`.

## Represented vs unrepresented evaluation shapes (epoch-20; mean/min/max denominators across assignments/seeds)

| Target | Direction | k | Subset | Supports defined | Shapes mean (min-max) | Eval blocks mean | Eval rows mean | Accuracy mean ± SD |
|---|---|---:|---|---:|---|---:|---:|---|
| color_diff | up | 0 | represented | 0 | — | — | — | — |
| color_diff | up | 0 | unrepresented | 15 | 10.00 (10-10) | 171.0 | 5472.0 | 0.4510 ± 0.0526 |
| color_diff | up | 1 | represented | 15 | 1.00 (1-1) | 17.1 | 548.3 | 0.4660 ± 0.0884 |
| color_diff | up | 1 | unrepresented | 15 | 9.00 (9-9) | 153.9 | 4923.7 | 0.4532 ± 0.0553 |
| color_diff | up | 2 | represented | 15 | 1.93 (1-2) | 33.3 | 1066.7 | 0.4578 ± 0.0807 |
| color_diff | up | 2 | unrepresented | 15 | 8.07 (8-9) | 137.7 | 4405.3 | 0.4575 ± 0.0551 |
| color_diff | up | 5 | represented | 15 | 4.07 (2-5) | 69.9 | 2237.9 | 0.4772 ± 0.0753 |
| color_diff | up | 5 | unrepresented | 15 | 5.93 (5-8) | 101.1 | 3234.1 | 0.4804 ± 0.0496 |
| color_diff | up | 10 | represented | 15 | 6.33 (4-8) | 108.6 | 3475.2 | 0.5038 ± 0.0622 |
| color_diff | up | 10 | unrepresented | 15 | 3.67 (2-6) | 62.4 | 1996.8 | 0.5068 ± 0.0547 |
| color_diff | up | 20 | represented | 15 | 8.80 (7-10) | 150.9 | 4829.9 | 0.5759 ± 0.0571 |
| color_diff | up | 20 | unrepresented | 11 | 1.64 (1-3) | 27.4 | 875.6 | 0.5829 ± 0.0547 |
| color_diff | up | 50 | represented | 15 | 10.00 (10-10) | 171.0 | 5472.0 | 0.7464 ± 0.0725 |
| color_diff | up | 50 | unrepresented | 0 | — | — | — | — |
| color_diff | up | 100 | represented | 15 | 10.00 (10-10) | 171.0 | 5472.0 | 0.9106 ± 0.0443 |
| color_diff | up | 100 | unrepresented | 0 | — | — | — | — |
| color_diff | up | 170 | represented | 15 | 10.00 (10-10) | 171.0 | 5472.0 | 0.9792 ± 0.0196 |
| color_diff | up | 170 | unrepresented | 0 | — | — | — | — |
| color_diff | down | 0 | represented | 0 | — | — | — | — |
| color_diff | down | 0 | unrepresented | 15 | 10.00 (10-10) | 171.0 | 5472.0 | 0.3867 ± 0.0450 |
| color_diff | down | 1 | represented | 15 | 1.00 (1-1) | 17.7 | 565.3 | 0.4042 ± 0.0991 |
| color_diff | down | 1 | unrepresented | 15 | 9.00 (9-9) | 153.3 | 4906.7 | 0.4132 ± 0.0418 |
| color_diff | down | 2 | represented | 15 | 1.93 (1-2) | 33.5 | 1070.9 | 0.4653 ± 0.0792 |
| color_diff | down | 2 | unrepresented | 15 | 8.07 (8-9) | 137.5 | 4401.1 | 0.4417 ± 0.0448 |
| color_diff | down | 5 | represented | 15 | 4.53 (3-5) | 77.9 | 2493.9 | 0.5352 ± 0.0682 |
| color_diff | down | 5 | unrepresented | 15 | 5.47 (5-7) | 93.1 | 2978.1 | 0.5182 ± 0.0557 |
| color_diff | down | 10 | represented | 15 | 7.27 (5-9) | 124.5 | 3985.1 | 0.6586 ± 0.0719 |
| color_diff | down | 10 | unrepresented | 15 | 2.73 (1-5) | 46.5 | 1486.9 | 0.6488 ± 0.1102 |
| color_diff | down | 20 | represented | 15 | 8.93 (8-10) | 152.9 | 4893.9 | 0.7970 ± 0.0551 |
| color_diff | down | 20 | unrepresented | 12 | 1.33 (1-2) | 22.6 | 722.7 | 0.7901 ± 0.0963 |
| color_diff | down | 50 | represented | 15 | 10.00 (10-10) | 171.0 | 5472.0 | 0.9426 ± 0.0199 |
| color_diff | down | 50 | unrepresented | 0 | — | — | — | — |
| color_diff | down | 100 | represented | 15 | 10.00 (10-10) | 171.0 | 5472.0 | 0.9855 ± 0.0067 |
| color_diff | down | 100 | unrepresented | 0 | — | — | — | — |
| color_diff | down | 170 | represented | 15 | 10.00 (10-10) | 171.0 | 5472.0 | 0.9966 ± 0.0016 |
| color_diff | down | 170 | unrepresented | 0 | — | — | — | — |
| texture_diff | up | 0 | represented | 0 | — | — | — | — |
| texture_diff | up | 0 | unrepresented | 15 | 10.00 (10-10) | 171.0 | 5472.0 | 0.5490 ± 0.0526 |
| texture_diff | up | 1 | represented | 15 | 1.00 (1-1) | 17.1 | 548.3 | 0.5575 ± 0.0893 |
| texture_diff | up | 1 | unrepresented | 15 | 9.00 (9-9) | 153.9 | 4923.7 | 0.5524 ± 0.0513 |
| texture_diff | up | 2 | represented | 15 | 1.93 (1-2) | 33.3 | 1066.7 | 0.5710 ± 0.0745 |
| texture_diff | up | 2 | unrepresented | 15 | 8.07 (8-9) | 137.7 | 4405.3 | 0.5561 ± 0.0507 |
| texture_diff | up | 5 | represented | 15 | 4.07 (2-5) | 69.9 | 2237.9 | 0.5828 ± 0.0635 |
| texture_diff | up | 5 | unrepresented | 15 | 5.93 (5-8) | 101.1 | 3234.1 | 0.5632 ± 0.0460 |
| texture_diff | up | 10 | represented | 15 | 6.33 (4-8) | 108.6 | 3475.2 | 0.6073 ± 0.0457 |
| texture_diff | up | 10 | unrepresented | 15 | 3.67 (2-6) | 62.4 | 1996.8 | 0.5902 ± 0.0385 |
| texture_diff | up | 20 | represented | 15 | 8.80 (7-10) | 150.9 | 4829.9 | 0.6394 ± 0.0313 |
| texture_diff | up | 20 | unrepresented | 11 | 1.64 (1-3) | 27.4 | 875.6 | 0.6044 ± 0.0769 |
| texture_diff | up | 50 | represented | 15 | 10.00 (10-10) | 171.0 | 5472.0 | 0.7361 ± 0.0214 |
| texture_diff | up | 50 | unrepresented | 0 | — | — | — | — |
| texture_diff | up | 100 | represented | 15 | 10.00 (10-10) | 171.0 | 5472.0 | 0.8458 ± 0.0175 |
| texture_diff | up | 100 | unrepresented | 0 | — | — | — | — |
| texture_diff | up | 170 | represented | 15 | 10.00 (10-10) | 171.0 | 5472.0 | 0.9148 ± 0.0019 |
| texture_diff | up | 170 | unrepresented | 0 | — | — | — | — |
| texture_diff | down | 0 | represented | 0 | — | — | — | — |
| texture_diff | down | 0 | unrepresented | 15 | 10.00 (10-10) | 171.0 | 5472.0 | 0.7391 ± 0.0986 |
| texture_diff | down | 1 | represented | 15 | 1.00 (1-1) | 17.7 | 565.3 | 0.7547 ± 0.1020 |
| texture_diff | down | 1 | unrepresented | 15 | 9.00 (9-9) | 153.3 | 4906.7 | 0.7439 ± 0.0967 |
| texture_diff | down | 2 | represented | 15 | 1.93 (1-2) | 33.5 | 1070.9 | 0.7523 ± 0.0877 |
| texture_diff | down | 2 | unrepresented | 15 | 8.07 (8-9) | 137.5 | 4401.1 | 0.7495 ± 0.0974 |
| texture_diff | down | 5 | represented | 15 | 4.53 (3-5) | 77.9 | 2493.9 | 0.7733 ± 0.0803 |
| texture_diff | down | 5 | unrepresented | 15 | 5.47 (5-7) | 93.1 | 2978.1 | 0.7644 ± 0.0829 |
| texture_diff | down | 10 | represented | 15 | 7.27 (5-9) | 124.5 | 3985.1 | 0.8056 ± 0.0567 |
| texture_diff | down | 10 | unrepresented | 15 | 2.73 (1-5) | 46.5 | 1486.9 | 0.7890 ± 0.0906 |
| texture_diff | down | 20 | represented | 15 | 8.93 (8-10) | 152.9 | 4893.9 | 0.8494 ± 0.0384 |
| texture_diff | down | 20 | unrepresented | 12 | 1.33 (1-2) | 22.6 | 722.7 | 0.8435 ± 0.0796 |
| texture_diff | down | 50 | represented | 15 | 10.00 (10-10) | 171.0 | 5472.0 | 0.9060 ± 0.0217 |
| texture_diff | down | 50 | unrepresented | 0 | — | — | — | — |
| texture_diff | down | 100 | represented | 15 | 10.00 (10-10) | 171.0 | 5472.0 | 0.9478 ± 0.0090 |
| texture_diff | down | 100 | unrepresented | 0 | — | — | — | — |
| texture_diff | down | 170 | represented | 15 | 10.00 (10-10) | 171.0 | 5472.0 | 0.9674 ± 0.0053 |
| texture_diff | down | 170 | unrepresented | 0 | — | — | — | — |

Evaluation shape denominators (blocks / rows): shape0: 17 blocks / 544 rows, shape1: 17 blocks / 544 rows, shape2: 17 blocks / 544 rows, shape3: 17 blocks / 544 rows, shape4: 19 blocks / 608 rows, shape5: 18 blocks / 576 rows, shape6: 16 blocks / 512 rows, shape7: 15 blocks / 480 rows, shape8: 15 blocks / 480 rows, shape9: 20 blocks / 640 rows. Shape denominators are unequal and only 10 shapes exist; coverage varies by seed/assignment and low-k unrepresented subsets can be empty at k=170; all represented/unrepresented comparisons are descriptive.
