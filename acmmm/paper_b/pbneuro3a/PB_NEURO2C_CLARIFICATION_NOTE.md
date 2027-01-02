# PB-NEURO-2C Clarification Note — Pooled vs Participant-Mean ECE & Transition-Net Accounting

Historical 2C files under `acmmm/paper_b/pbneuro2c/` are preserved untouched.

## 1. Pooled ECE vs Participant-Mean ECE (2C calibrated, `dev_test` 20 participants, 15 paired runs)

In 2C Section 1 (expert table), ECE was computed **pooled** across all 18,287 `dev_test` epochs. In 2C Section 2 (arm comparison table), ECE was computed **per participant** and averaged across the 20 participants. Because 15-bin finite-sample ECE is upward biased on smaller per-participant counts (~914 epochs vs 18,287 pooled), participant-mean ECE is systematically higher than pooled ECE. Both are tabulated side-by-side below:

| Family | Arm | Pooled ECE | Participant-Mean ECE | Difference (Part−Pool) |
|---|---|---:|---:|---:|
| GRU | C | 0.0119 | 0.0564 | +0.0445 |
| GRU | H | 0.0233 | 0.0553 | +0.0321 |
| GRU | AVG | 0.0147 | 0.0550 | +0.0403 |
| GRU | WAVG | 0.0207 | 0.0551 | +0.0344 |
| GRU | G | 0.0169 | 0.0544 | +0.0375 |
| GRU | MG | 0.0178 | 0.0526 | +0.0349 |
| GRU | MU | 0.0176 | 0.0549 | +0.0373 |
| GRU | add_dis_conf | 0.0170 | 0.0527 | +0.0357 |
| TCN | C | 0.0119 | 0.0564 | +0.0445 |
| TCN | H | 0.0130 | 0.0559 | +0.0429 |
| TCN | AVG | 0.0138 | 0.0560 | +0.0423 |
| TCN | WAVG | 0.0127 | 0.0558 | +0.0431 |
| TCN | G | 0.0127 | 0.0550 | +0.0423 |
| TCN | MG | 0.0126 | 0.0546 | +0.0421 |
| TCN | MU | 0.0135 | 0.0556 | +0.0421 |
| TCN | add_dis_conf | 0.0121 | 0.0543 | +0.0423 |

## 2. Exact Net-Correction Partition (`overall = stable + transition + other_boundary`, mean/run vs `H`)

| Family | Arm | Overall Net | Stable Interior Net | Transition Net | Other Boundary Net | Check Sum |
|---|---|---:|---:|---:|---:|---:|
| GRU | WAVG | +20.7 | -1.4 | +22.5 | -0.3 | +20.7 |
| GRU | MG | +32.1 | -8.5 | +36.1 | +4.5 | +32.1 |
| GRU | MU | +39.3 | -9.6 | +45.0 | +3.9 | +39.3 |
| GRU | add_dis_conf | +55.7 | +5.9 | +40.7 | +9.0 | +55.7 |
| TCN | WAVG | +37.1 | +6.3 | +36.1 | -5.2 | +37.1 |
| TCN | MG | +54.5 | +15.1 | +43.6 | -4.1 | +54.5 |
| TCN | MU | +53.1 | +5.3 | +52.6 | -4.8 | +53.1 |
| TCN | add_dis_conf | +64.3 | +23.0 | +44.5 | -3.3 | +64.3 |
