# A3-9E Control Tables
**Status:** `A3_9E_ANALYSIS_VERIFIED`; all controls recomputed independently by `A3_9E_VERIFY_VERIFIED`.

## Summary controls

| Control | Scope | Metric | Value |
|---|---|---|---|
| q0_ct_parity | ADD2+FUSE2 x5 seeds | all_exact | True |
| q0_ct_parity | all pairs | max_state_diff | 0.0 |
| q0_ct_parity | all pairs | max_logit_diff | 0.0 |
| q0_ct_parity | all pairs | max_train_loss_diff | 0.0 |
| q1_swapped_head | 10 pairs | all_pass | True |
| q1_swapped_head | 10 pairs | max_state_diff | 0.0 |
| q1_swapped_head | 10 pairs | max_logit_diff | 0.0 |
| q1_swapped_head | 10 pairs | max_score_sum | 0.0 |
| additive_bounds | ADD2 all q/seeds/targets/epochs | max_block_nll_violation_below_ln2 | 0.0 |
| additive_bounds | ADD2 | max_aggregate_U | -1.3930264661676794e-05 |
| additive_bounds | ADD2 | pass | True |
| identity | all primary scores | max_uc_resid | 1.7763568394002505e-15 |
| identity | all primary scores | max_ut_resid | 1.7763568394002505e-15 |
| identity | all primary scores | max_diff_resid | 2.6645352591003757e-15 |
| identity | all primary scores | pass | True |
| init_parity | per seed ordinary | encoder_parity | True |
| init_parity | within arm | full_init_parity | True |

## q=0 C/T training and prediction parity (per arm/seed, primary epochs 1,2,5,10,20)

| Arm | Seed | Label identical | Max state diff | Max eval logit diff | Pred identical | Max train-loss diff | Exact |
|---|---:|---|---:|---:|---|---:|---|
| ADD2 | 42 | True | 0.00e+00 | 0.00e+00 | True | 0.00e+00 | True |
| ADD2 | 1027 | True | 0.00e+00 | 0.00e+00 | True | 0.00e+00 | True |
| ADD2 | 3407 | True | 0.00e+00 | 0.00e+00 | True | 0.00e+00 | True |
| ADD2 | 67 | True | 0.00e+00 | 0.00e+00 | True | 0.00e+00 | True |
| ADD2 | 666 | True | 0.00e+00 | 0.00e+00 | True | 0.00e+00 | True |
| FUSE2 | 42 | True | 0.00e+00 | 0.00e+00 | True | 0.00e+00 | True |
| FUSE2 | 1027 | True | 0.00e+00 | 0.00e+00 | True | 0.00e+00 | True |
| FUSE2 | 3407 | True | 0.00e+00 | 0.00e+00 | True | 0.00e+00 | True |
| FUSE2 | 67 | True | 0.00e+00 | 0.00e+00 | True | 0.00e+00 | True |
| FUSE2 | 666 | True | 0.00e+00 | 0.00e+00 | True | 0.00e+00 | True |

## q=1 FUSE2 output-head-swapped control (ordinary C vs swapped T; ordinary T vs swapped C)

| Seed | Ordinary target | Swapped target | Max state diff | Max logit diff | Max score sum | Min complement pred fraction | Pass |
|---:|---|---|---:|---:|---:|---:|---|
| 42 | color_diff | texture_diff | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.0000 | True |
| 42 | texture_diff | color_diff | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.0000 | True |
| 1027 | color_diff | texture_diff | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.0000 | True |
| 1027 | texture_diff | color_diff | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.0000 | True |
| 3407 | color_diff | texture_diff | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.0000 | True |
| 3407 | texture_diff | color_diff | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.0000 | True |
| 67 | color_diff | texture_diff | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.0000 | True |
| 67 | texture_diff | color_diff | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.0000 | True |
| 666 | color_diff | texture_diff | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.0000 | True |
| 666 | texture_diff | color_diff | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.0000 | True |

## Additive bounds and identities

- ADD2 additive bounds across all primary recorded epochs: max block NLL violation below ln2 `0.000e+00`, max aggregate U `-1.393e-05`, pass `True` (threshold 1e-6).
- Identity residuals across all primary scores: max `|UC-(DC/4-M)|=1.776e-15`, `|UT-(DT/4-M)|=1.776e-15`, `|UC-UT-(DC-DT)/4|=2.665e-15`, pass `True` (tolerance 1e-8).
- Initialization parity: encoder `True`; full init within arm/target/q `True`.

## Secondary A3-8G selection/calibration (separate descriptive)

- Ordinary runs: raw intended U mean `+0.2031`, calibrated intended U mean `+0.2517`; mean selected epoch `38.04`, mean epochs run `54.69`. Full rows: `A3_9E_SECONDARY_TABLES.csv`.
