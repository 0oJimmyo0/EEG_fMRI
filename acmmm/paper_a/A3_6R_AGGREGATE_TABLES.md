# A3-6R Aggregate Tables

## Gate 2 — utilization diagnostics & replay parity

- Plain replay metric/logit max err: `0.0`; instrumented replay max err: `0.0`; epoch/lr/pen mismatches: `0`.
- Penalty-response parity at historical scale: `20/20`, max err `0.0`, mismatches `0`.

### Penalty-response curves

| Domain | Task | Scale | n | mean val_sel NLL | mean raw NLL | mean acc | mean ep | ep1 frac | mean gate | hinge active frac | train total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| comm | Task_A | 0.0 | 5 | 0.5857 | 0.6900 | 0.7166 | 13.6000 | 0.0000 | 0.0279 | 0.1179 | 1.8032 |
| comm | Task_A | 0.25 | 5 | 0.5856 | 0.6899 | 0.7167 | 13.6000 | 0.0000 | 0.0279 | 0.1179 | 1.8033 |
| comm | Task_A | 0.5 | 5 | 0.5856 | 0.6898 | 0.7166 | 13.6000 | 0.0000 | 0.0279 | 0.1179 | 1.8034 |
| comm | Task_A | 1.0 | 5 | 0.5856 | 0.6897 | 0.7168 | 13.6000 | 0.0000 | 0.0279 | 0.1179 | 1.8036 |
| comm | Task_A | 2.0 | 5 | 0.5856 | 0.6894 | 0.7169 | 13.6000 | 0.0000 | 0.0279 | 0.1179 | 1.8041 |
| comm | Task_A | 4.0 | 5 | 0.5856 | 0.6890 | 0.7170 | 13.6000 | 0.0000 | 0.0279 | 0.1179 | 1.8050 |
| comm | Task_A | 8.0 | 5 | 0.5854 | 0.6882 | 0.7169 | 13.6000 | 0.0000 | 0.0279 | 0.1173 | 1.8068 |
| comm | Task_A | 16.0 | 5 | 0.5849 | 0.6866 | 0.7166 | 13.6000 | 0.0000 | 0.0279 | 0.1170 | 1.8091 |
| comm | Task_A | 32.0 | 5 | 0.5841 | 0.6975 | 0.7186 | 14.8000 | 0.0000 | 0.0277 | 0.0938 | 1.7743 |
| comm | Task_A | 64.0 | 5 | 0.5835 | 0.6910 | 0.7179 | 14.8000 | 0.0000 | 0.0277 | 0.0963 | 1.7870 |
| comm | Task_B | 0.0 | 5 | 0.6004 | 0.7568 | 0.7142 | 25.4000 | 0.0000 | 0.0215 | 0.1331 | 1.6597 |
| comm | Task_B | 0.25 | 5 | 0.6003 | 0.7567 | 0.7142 | 25.4000 | 0.0000 | 0.0215 | 0.1331 | 1.6598 |
| comm | Task_B | 0.5 | 5 | 0.6001 | 0.7568 | 0.7146 | 25.4000 | 0.0000 | 0.0215 | 0.1331 | 1.6599 |
| comm | Task_B | 1.0 | 5 | 0.5993 | 0.7570 | 0.7148 | 25.4000 | 0.0000 | 0.0215 | 0.1331 | 1.6598 |
| comm | Task_B | 2.0 | 5 | 0.5987 | 0.7571 | 0.7147 | 25.4000 | 0.0000 | 0.0215 | 0.1335 | 1.6598 |
| comm | Task_B | 4.0 | 5 | 0.5986 | 0.7566 | 0.7136 | 25.4000 | 0.0000 | 0.0214 | 0.1327 | 1.6591 |
| comm | Task_B | 8.0 | 5 | 0.5973 | 0.7561 | 0.7130 | 25.4000 | 0.0000 | 0.0214 | 0.1316 | 1.6590 |
| comm | Task_B | 16.0 | 5 | 0.5954 | 0.7547 | 0.7127 | 25.4000 | 0.0000 | 0.0216 | 0.1326 | 1.6607 |
| comm | Task_B | 32.0 | 5 | 0.5968 | 0.7516 | 0.7124 | 25.4000 | 0.0000 | 0.0217 | 0.1327 | 1.6612 |
| comm | Task_B | 64.0 | 5 | 0.6009 | 0.7445 | 0.7146 | 25.4000 | 0.0000 | 0.0218 | 0.1368 | 1.6603 |
| cremad | Task_A | 0.0 | 5 | 1.0417 | 1.0021 | 0.5378 | 1.0000 | 1.0000 | 0.0577 | 0.5755 | 2.7046 |
| cremad | Task_A | 0.25 | 5 | 1.0417 | 1.0020 | 0.5378 | 1.0000 | 1.0000 | 0.0577 | 0.5755 | 2.7047 |
| cremad | Task_A | 0.5 | 5 | 1.0416 | 1.0020 | 0.5378 | 1.0000 | 1.0000 | 0.0577 | 0.5755 | 2.7048 |
| cremad | Task_A | 1.0 | 5 | 1.0416 | 1.0020 | 0.5379 | 1.0000 | 1.0000 | 0.0577 | 0.5756 | 2.7049 |
| cremad | Task_A | 2.0 | 5 | 1.0415 | 1.0019 | 0.5376 | 1.0000 | 1.0000 | 0.0577 | 0.5756 | 2.7051 |
| cremad | Task_A | 4.0 | 5 | 1.0414 | 1.0018 | 0.5373 | 1.0000 | 1.0000 | 0.0577 | 0.5754 | 2.7056 |
| cremad | Task_A | 8.0 | 5 | 1.0411 | 1.0015 | 0.5368 | 1.0000 | 1.0000 | 0.0577 | 0.5757 | 2.7065 |
| cremad | Task_A | 16.0 | 5 | 1.0405 | 1.0010 | 0.5378 | 1.0000 | 1.0000 | 0.0577 | 0.5763 | 2.7084 |
| cremad | Task_A | 32.0 | 5 | 1.0394 | 1.0000 | 0.5365 | 1.0000 | 1.0000 | 0.0577 | 0.5776 | 2.7121 |
| cremad | Task_A | 64.0 | 5 | 1.0370 | 0.9981 | 0.5365 | 1.0000 | 1.0000 | 0.0578 | 0.5778 | 2.7197 |
| cremad | Task_B | 0.0 | 5 | 1.0487 | 1.0098 | 0.5265 | 1.0000 | 1.0000 | 0.0432 | 0.6183 | 2.7270 |
| cremad | Task_B | 0.25 | 5 | 1.0486 | 1.0097 | 0.5265 | 1.0000 | 1.0000 | 0.0432 | 0.6183 | 2.7271 |
| cremad | Task_B | 0.5 | 5 | 1.0486 | 1.0097 | 0.5265 | 1.0000 | 1.0000 | 0.0432 | 0.6183 | 2.7271 |
| cremad | Task_B | 1.0 | 5 | 1.0485 | 1.0097 | 0.5265 | 1.0000 | 1.0000 | 0.0432 | 0.6184 | 2.7272 |
| cremad | Task_B | 2.0 | 5 | 1.0484 | 1.0095 | 0.5265 | 1.0000 | 1.0000 | 0.0432 | 0.6185 | 2.7274 |
| cremad | Task_B | 4.0 | 5 | 1.0481 | 1.0093 | 0.5265 | 1.0000 | 1.0000 | 0.0432 | 0.6187 | 2.7278 |
| cremad | Task_B | 8.0 | 5 | 1.0476 | 1.0088 | 0.5268 | 1.0000 | 1.0000 | 0.0432 | 0.6192 | 2.7285 |
| cremad | Task_B | 16.0 | 5 | 1.0465 | 1.0079 | 0.5271 | 1.0000 | 1.0000 | 0.0432 | 0.6196 | 2.7299 |
| cremad | Task_B | 32.0 | 5 | 1.0445 | 1.0062 | 0.5267 | 1.0000 | 1.0000 | 0.0432 | 0.6205 | 2.7328 |
| cremad | Task_B | 64.0 | 5 | 1.0407 | 1.0029 | 0.5281 | 1.0000 | 1.0000 | 0.0432 | 0.6224 | 2.7384 |

### Historical selected-epoch training diagnostics (replay; mean over cells)

| Group | n | epoch | gate mean | gate >0.5 frac | hinge active | grad dom/task | grad syn/task | cos task-dom | cos task-syn | update fusion | update other | leak max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Task_A | 10 | 7.3000 | 0.0428 | 0.0142 | 0.3461 | 0.0028 | 0.0182 | -0.4571 | 0.2084 | 0.0582 | 0.1238 | 0.000000000000 |
| Task_B | 10 | 13.2000 | 0.0324 | 0.0105 | 0.3762 | 0.0016 | 0.0148 | -0.3066 | 0.2063 | 0.0572 | 0.1384 | 0.000000000000 |

### Batch-order / batch-size diagnostic variants (seed42, historical lr/pen)

| Cell | variant | epoch | raw NLL | raw acc | delta raw NLL vs base |
|---|---|---:|---:|---:|---:|
| seed42_comm_Task_A_batch_order | alt1 | 13 | 0.7998 | 0.6767 | 0.0918 |
| seed42_comm_Task_A_batch_order | alt2 | 4 | 0.6621 | 0.7072 | -0.0459 |
| seed42_comm_Task_A_batch_size | 128 | 3 | 0.5841 | 0.7461 | -0.1239 |
| seed42_comm_Task_A_batch_size | 512 | 21 | 0.7596 | 0.6578 | 0.0517 |
| seed42_comm_Task_B_batch_order | alt1 | 21 | 0.7165 | 0.6950 | -0.0363 |
| seed42_comm_Task_B_batch_order | alt2 | 16 | 0.8453 | 0.6811 | 0.0925 |
| seed42_comm_Task_B_batch_size | 128 | 2 | 0.7820 | 0.6467 | 0.0291 |
| seed42_comm_Task_B_batch_size | 512 | 21 | 0.7674 | 0.6406 | 0.0145 |
| seed42_cremad_Task_A_batch_order | alt1 | 1 | 0.9613 | 0.5468 | -0.0101 |
| seed42_cremad_Task_A_batch_order | alt2 | 1 | 0.9557 | 0.5437 | -0.0156 |
| seed42_cremad_Task_A_batch_size | 128 | 1 | 1.1314 | 0.5421 | 0.1600 |
| seed42_cremad_Task_A_batch_size | 512 | 1 | 0.9626 | 0.5405 | -0.0087 |
| seed42_cremad_Task_B_batch_order | alt1 | 1 | 0.9785 | 0.5381 | 0.0107 |
| seed42_cremad_Task_B_batch_order | alt2 | 1 | 0.9710 | 0.5373 | 0.0032 |
| seed42_cremad_Task_B_batch_size | 128 | 1 | 1.0954 | 0.5381 | 0.1275 |
| seed42_cremad_Task_B_batch_size | 512 | 1 | 0.9715 | 0.5206 | 0.0036 |

### Per-batch coefficient of variation (all epochs)

| Cell | n batches | CV train loss | CV gate | CV grad task | CV grad dom | CV grad syn | CV update fusion |
|---|---:|---:|---:|---:|---:|---:|---:|
| seed1027_comm_Task_A | 235 | 0.2915 | 0.9335 | 1.5392 | 1.7272 | 6.8206 | 0.5234 |
| seed1027_comm_Task_B | 230 | 0.2888 | 0.9739 | 1.6254 | 1.7075 | 4.8903 | 0.6199 |
| seed1027_cremad_Task_A | 336 | 0.1175 | 0.2697 | 0.5078 | 0.5137 | 0.8534 | 0.6122 |
| seed1027_cremad_Task_B | 336 | 0.1222 | 0.2496 | 0.5172 | 0.4252 | 0.8342 | 0.6067 |
| seed3407_comm_Task_A | 135 | 0.2830 | 0.8497 | 1.3315 | 1.1046 | 2.7949 | 0.5812 |
| seed3407_comm_Task_B | 120 | 0.2724 | 1.3461 | 1.3614 | 1.3158 | 1.1528 | 0.4894 |
| seed3407_cremad_Task_A | 336 | 0.1187 | 0.2560 | 0.5027 | 0.4884 | 0.7787 | 0.5945 |
| seed3407_cremad_Task_B | 336 | 0.1182 | 0.2726 | 0.5105 | 0.4132 | 1.0238 | 0.6365 |
| seed42_comm_Task_A | 120 | 0.3079 | 0.8451 | 1.3073 | 1.4972 | 1.1389 | 0.7071 |
| seed42_comm_Task_B | 225 | 0.3176 | 1.5130 | 1.6576 | 1.4932 | 1.8918 | 0.5652 |
| seed42_cremad_Task_A | 336 | 0.1176 | 0.2996 | 0.5051 | 0.5080 | 0.6595 | 0.6120 |
| seed42_cremad_Task_B | 336 | 0.1252 | 0.2725 | 0.5086 | 0.4971 | 0.7247 | 0.6394 |
| seed666_comm_Task_A | 175 | 0.2752 | 1.2135 | 1.3398 | 1.8505 | 1.9313 | 0.4062 |
| seed666_comm_Task_B | 175 | 0.3148 | 1.1389 | 1.5072 | 2.0288 | 4.2662 | 0.5738 |
| seed666_cremad_Task_A | 336 | 0.1227 | 0.3235 | 0.4893 | 0.5084 | 0.6430 | 0.5927 |
| seed666_cremad_Task_B | 336 | 0.1235 | 0.2938 | 0.4624 | 0.4624 | 0.8155 | 0.6347 |
| seed67_comm_Task_A | 175 | 0.2885 | 0.6973 | 1.5693 | 1.5355 | 3.3659 | 0.5423 |
| seed67_comm_Task_B | 385 | 0.3389 | 1.3852 | 1.7130 | 3.7321 | 6.2916 | 0.7131 |
| seed67_cremad_Task_A | 336 | 0.1296 | 0.3755 | 0.4550 | 0.4728 | 0.6700 | 0.5905 |
| seed67_cremad_Task_B | 336 | 0.1267 | 0.3710 | 0.4683 | 0.4535 | 0.6744 | 0.6104 |

### Checkpoint diagnostics (frozen selected checkpoints; clean features)

| Cell | selected epoch | val_sel gate | val_cal gate | eval gate | val_sel hinge | val_cal hinge | eval hinge | eval NLL | replay logit err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| seed1027_comm_Task_A | 27 | 0.0595 | 0.0402 | 0.0722 | 0.1797 | 0.2105 | 0.2233 | 0.7076 | 0.00e+00 |
| seed1027_comm_Task_B | 26 | 0.0727 | 0.0794 | 0.0820 | 0.1797 | 0.2010 | 0.2356 | 0.7298 | 0.00e+00 |
| seed1027_cremad_Task_A | 1 | 0.0733 | 0.0699 | 0.0695 | 0.4722 | 0.4144 | 0.4333 | 0.9750 | 0.00e+00 |
| seed1027_cremad_Task_B | 1 | 0.0686 | 0.0656 | 0.0605 | 0.4422 | 0.4233 | 0.4373 | 0.9798 | 0.00e+00 |
| seed3407_comm_Task_A | 7 | 0.0889 | 0.0783 | 0.0726 | 0.2423 | 0.2345 | 0.2017 | 0.6100 | 0.00e+00 |
| seed3407_comm_Task_B | 4 | 0.0540 | 0.0665 | 0.0682 | 0.2775 | 0.2699 | 0.3044 | 0.7323 | 0.00e+00 |
| seed3407_cremad_Task_A | 1 | 0.0755 | 0.0590 | 0.0728 | 0.4311 | 0.4089 | 0.4675 | 1.0644 | 0.00e+00 |
| seed3407_cremad_Task_B | 1 | 0.0745 | 0.0626 | 0.0650 | 0.4522 | 0.4022 | 0.4563 | 1.0558 | 0.00e+00 |
| seed42_comm_Task_A | 4 | 0.0401 | 0.0445 | 0.0610 | 0.1983 | 0.2768 | 0.2717 | 0.7079 | 0.00e+00 |
| seed42_comm_Task_B | 25 | 0.0628 | 0.0750 | 0.0721 | 0.2110 | 0.2634 | 0.2428 | 0.7528 | 0.00e+00 |
| seed42_cremad_Task_A | 1 | 0.0807 | 0.0576 | 0.0676 | 0.4733 | 0.4756 | 0.4484 | 0.9714 | 0.00e+00 |
| seed42_cremad_Task_B | 1 | 0.0710 | 0.0680 | 0.0661 | 0.4967 | 0.5133 | 0.4643 | 0.9679 | 0.00e+00 |
| seed666_comm_Task_A | 15 | 0.0722 | 0.0796 | 0.0759 | 0.1875 | 0.2768 | 0.2356 | 0.7046 | 0.00e+00 |
| seed666_comm_Task_B | 15 | 0.0471 | 0.0625 | 0.0593 | 0.2083 | 0.2500 | 0.2789 | 0.7617 | 0.00e+00 |
| seed666_cremad_Task_A | 1 | 0.0804 | 0.0615 | 0.0708 | 0.4144 | 0.4233 | 0.4317 | 0.9998 | 0.00e+00 |
| seed666_cremad_Task_B | 1 | 0.0654 | 0.0644 | 0.0654 | 0.4433 | 0.4467 | 0.4468 | 1.0132 | 0.00e+00 |
| seed67_comm_Task_A | 15 | 0.0660 | 0.0667 | 0.0700 | 0.2246 | 0.2632 | 0.2261 | 0.7060 | 0.00e+00 |
| seed67_comm_Task_B | 57 | 0.0656 | 0.0828 | 0.0784 | 0.1398 | 0.1667 | 0.2200 | 0.8039 | 0.00e+00 |
| seed67_cremad_Task_A | 1 | 0.0811 | 0.0706 | 0.0687 | 0.4767 | 0.4333 | 0.4825 | 0.9949 | 0.00e+00 |
| seed67_cremad_Task_B | 1 | 0.0595 | 0.0565 | 0.0594 | 0.4500 | 0.4333 | 0.4865 | 1.0229 | 0.00e+00 |
- Checkpoint verification: `A3_6R_GATE2_CHECKPOINT_VERIFIED`, files `20/20`, max replay logit err `0.0`.

## Gate 3 — controlled recovery (all new arms)

- Status: `A3_6R_GATE3_RECOVERY_VERIFIED`; new files `350/350`; restricted-7 parity: `{'expected': 70, 'matches_historical_MSCR_FULL': True, 'max_logits_diff': 0.0, 'mismatch_count': 0, 'n_checked': 70}`.
- Decisions: gate-underutilization `GATE_UNDERUTILIZATION_RECOVERS`; grid limitation `GRID_LIMITATION_RECOVERS`; routing/schedule `NO_SIGNIFICANT_ROUTING_SCHEDULE_EFFECT`; calibration `CALIBRATION_EXPLAINS_RAW_GAIN`; optimization `OPTIMIZATION_DEGRADATION_DOCUMENTED`.

| Family | Contrast | mean | Bonf 95% CI | p_two_bonf | TOST p_bonf | equiv |
|---|---|---:|---|---:|---:|---|
| F1_recovery_ext_comm_B1026_raw | MSCR_EXT G_B vs VANILLA (raw_nll) | -0.0114 | [-0.0634, 0.0406] | 1.0000 | 1.0000 | NO |
| F1_recovery_ext_comm_B1026_raw | MSCR_EXT D vs VANILLA (raw_nll) | -0.0110 | [-0.0800, 0.0579] | 1.0000 | 1.0000 | NO |
| F1_recovery_ext_comm_B1026_raw | MSCR_EXT R_NLL_B vs HIST_MSCR (raw_nll) | -0.0055 | [-0.0563, 0.0453] | 1.0000 | 1.0000 | NO |
| F1_recovery_ext_comm_B1026_raw | MSCR_EXT R_D vs HIST_MSCR (raw_nll) | -0.0030 | [-0.0665, 0.0605] | 1.0000 | 1.0000 | NO |
| F2_recovery_ungated_comm_B1026_raw | MSCR_UNGATED G_B vs VANILLA (raw_nll) | -0.0049 | [-0.0439, 0.0341] | 1.0000 | 1.0000 | NO |
| F2_recovery_ungated_comm_B1026_raw | MSCR_UNGATED D vs VANILLA (raw_nll) | -0.0149 | [-0.0532, 0.0233] | 0.6706 | 1.0000 | NO |
| F2_recovery_ungated_comm_B1026_raw | MSCR_UNGATED R_NLL_B vs HIST_MSCR (raw_nll) | 0.0010 | [-0.0199, 0.0218] | 1.0000 | 0.2701 | NO |
| F2_recovery_ungated_comm_B1026_raw | MSCR_UNGATED R_D vs HIST_MSCR (raw_nll) | -0.0069 | [-0.0408, 0.0271] | 1.0000 | 1.0000 | NO |
| F3_recovery_ext_cremad_Bfull_raw | MSCR_EXT G_B vs VANILLA (raw_nll) | 0.0051 | [0.0030, 0.0072] | 0.0000 | 0.0000 | YES |
| F3_recovery_ext_cremad_Bfull_raw | MSCR_EXT D vs VANILLA (raw_nll) | 0.0004 | [-0.0021, 0.0028] | 1.0000 | 0.0000 | YES |
| F3_recovery_ext_cremad_Bfull_raw | MSCR_EXT R_NLL_B vs HIST_MSCR (raw_nll) | 0.0037 | [0.0021, 0.0053] | 0.0001 | 0.0000 | YES |
| F3_recovery_ext_cremad_Bfull_raw | MSCR_EXT R_D vs HIST_MSCR (raw_nll) | 0.0002 | [-0.0016, 0.0020] | 1.0000 | 0.0000 | YES |
| F4_recovery_ungated_cremad_Bfull_raw | MSCR_UNGATED G_B vs VANILLA (raw_nll) | 0.0073 | [0.0027, 0.0119] | 0.0021 | 0.2160 | NO |
| F4_recovery_ungated_cremad_Bfull_raw | MSCR_UNGATED D vs VANILLA (raw_nll) | -0.0051 | [-0.0122, 0.0020] | 0.2351 | 0.1342 | NO |
| F4_recovery_ungated_cremad_Bfull_raw | MSCR_UNGATED R_NLL_B vs HIST_MSCR (raw_nll) | 0.0058 | [0.0017, 0.0100] | 0.0051 | 0.0243 | YES |
| F4_recovery_ungated_cremad_Bfull_raw | MSCR_UNGATED R_D vs HIST_MSCR (raw_nll) | -0.0053 | [-0.0120, 0.0014] | 0.1605 | 0.1246 | NO |
| F5_routing_l2_comm_B1026_raw | L2_FUSION_EP G_B vs VANILLA (raw_nll) | 0.0425 | [-0.1029, 0.1879] | 1.0000 | 1.0000 | NO |
| F5_routing_l2_comm_B1026_raw | L2_FUSION_EP D vs VANILLA (raw_nll) | 0.0392 | [-0.0748, 0.1533] | 1.0000 | 1.0000 | NO |
| F5_routing_l2_comm_B1026_raw | L2_FUSION_ALL G_B vs VANILLA (raw_nll) | 0.1480 | [-0.0317, 0.3277] | 0.0996 | 1.0000 | NO |
| F5_routing_l2_comm_B1026_raw | L2_FUSION_ALL D vs VANILLA (raw_nll) | 0.1152 | [-0.0799, 0.3103] | 0.2980 | 1.0000 | NO |
| F5_routing_l2_comm_B1026_raw | L2_FUSION_EP R_NLL_B vs HIST_INTACT_L2 (raw_nll) | -0.0571 | [-0.3122, 0.1980] | 1.0000 | 1.0000 | NO |
| F5_routing_l2_comm_B1026_raw | L2_FUSION_EP R_D vs HIST_INTACT_L2 (raw_nll) | -0.0397 | [-0.2576, 0.1783] | 1.0000 | 1.0000 | NO |
| F5_routing_l2_comm_B1026_raw | L2_FUSION_ALL R_NLL_B vs HIST_INTACT_L2 (raw_nll) | 0.0484 | [-0.0658, 0.1626] | 0.7667 | 1.0000 | NO |
| F5_routing_l2_comm_B1026_raw | L2_FUSION_ALL R_D vs HIST_INTACT_L2 (raw_nll) | 0.0363 | [-0.1451, 0.2177] | 1.0000 | 1.0000 | NO |
| F5_routing_l2_comm_B1026_raw | L2_FUSION_ALL R_NLL_B vs L2_FUSION_EP (raw_nll) | 0.1055 | [-0.1597, 0.3706] | 0.8991 | 1.0000 | NO |
| F5_routing_l2_comm_B1026_raw | L2_FUSION_ALL R_D vs L2_FUSION_EP (raw_nll) | 0.0760 | [-0.1847, 0.3367] | 1.0000 | 1.0000 | NO |
| F6_released_comm_B1026_raw | MSCR_RELEASED G_B vs VANILLA (raw_nll) | -0.0025 | [-0.0144, 0.0094] | 1.0000 | 0.1067 | NO |
| F6_released_comm_B1026_raw | MSCR_RELEASED D vs VANILLA (raw_nll) | 0.0063 | [-0.0492, 0.0618] | 1.0000 | 1.0000 | NO |
| F6_released_comm_B1026_raw | MSCR_RELEASED R_NLL_B vs HIST_MSCR (raw_nll) | 0.0033 | [-0.0318, 0.0385] | 1.0000 | 0.9176 | NO |
| F6_released_comm_B1026_raw | MSCR_RELEASED R_D vs HIST_MSCR (raw_nll) | 0.0143 | [-0.0450, 0.0737] | 1.0000 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | MSCR_EXT G_B vs VANILLA (raw_nll) | -0.0182 | [-0.2266, 0.1902] | 1.0000 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | MSCR_EXT D vs VANILLA (raw_nll) | 0.0895 | [-0.1333, 0.3123] | 1.0000 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | MSCR_EXT R_NLL_B vs HIST_MSCR (raw_nll) | 0.0048 | [-0.1481, 0.1577] | 1.0000 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | MSCR_EXT R_D vs HIST_MSCR (raw_nll) | 0.0165 | [-0.1350, 0.1679] | 1.0000 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | MSCR_UNGATED G_B vs VANILLA (raw_nll) | 0.0205 | [-0.1840, 0.2250] | 1.0000 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | MSCR_UNGATED D vs VANILLA (raw_nll) | 0.0261 | [-0.3587, 0.4109] | 1.0000 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | MSCR_UNGATED R_NLL_B vs HIST_MSCR (raw_nll) | 0.0435 | [-0.0857, 0.1727] | 1.0000 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | MSCR_UNGATED R_D vs HIST_MSCR (raw_nll) | -0.0470 | [-0.4203, 0.3264] | 1.0000 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | MSCR_RELEASED G_B vs VANILLA (raw_nll) | 0.0043 | [-0.0803, 0.0889] | 1.0000 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | MSCR_RELEASED D vs VANILLA (raw_nll) | 0.0446 | [-0.2100, 0.2992] | 1.0000 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | MSCR_RELEASED R_NLL_B vs HIST_MSCR (raw_nll) | 0.0273 | [-0.1002, 0.1548] | 1.0000 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | MSCR_RELEASED R_D vs HIST_MSCR (raw_nll) | -0.0285 | [-0.2672, 0.2102] | 1.0000 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | L2_FUSION_EP G_B vs VANILLA (raw_nll) | 0.0791 | [-0.0396, 0.1978] | 0.2158 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | L2_FUSION_EP D vs VANILLA (raw_nll) | 0.0463 | [-0.1622, 0.2549] | 1.0000 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | L2_FUSION_EP R_NLL_B vs HIST_INTACT_L2 (raw_nll) | 0.0135 | [-0.0815, 0.1085] | 1.0000 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | L2_FUSION_EP R_D vs HIST_INTACT_L2 (raw_nll) | 0.0449 | [-0.1720, 0.2618] | 1.0000 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | L2_FUSION_ALL G_B vs VANILLA (raw_nll) | 0.0946 | [-0.0244, 0.2135] | 0.1158 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | L2_FUSION_ALL D vs VANILLA (raw_nll) | 0.0061 | [-0.1695, 0.1818] | 1.0000 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | L2_FUSION_ALL R_NLL_B vs HIST_INTACT_L2 (raw_nll) | 0.0290 | [-0.0649, 0.1229] | 1.0000 | 1.0000 | NO |
| F7_secondary_comm_B8190_raw | L2_FUSION_ALL R_D vs HIST_INTACT_L2 (raw_nll) | 0.0047 | [-0.2428, 0.2522] | 1.0000 | 1.0000 | NO |
| F8_secondary_cremad_Bfull_cal | MSCR_EXT G_B vs VANILLA (cal_nll) | 0.0003 | [-0.0006, 0.0012] | 1.0000 | 0.0000 | YES |
| F8_secondary_cremad_Bfull_cal | MSCR_EXT D vs VANILLA (cal_nll) | 0.0001 | [-0.0006, 0.0007] | 1.0000 | 0.0000 | YES |
| F8_secondary_cremad_Bfull_cal | MSCR_EXT R_NLL_B vs HIST_MSCR (cal_nll) | 0.0002 | [-0.0005, 0.0009] | 1.0000 | 0.0000 | YES |
| F8_secondary_cremad_Bfull_cal | MSCR_EXT R_D vs HIST_MSCR (cal_nll) | 0.0001 | [-0.0004, 0.0006] | 1.0000 | 0.0000 | YES |
| F8_secondary_cremad_Bfull_cal | MSCR_UNGATED G_B vs VANILLA (cal_nll) | -0.0013 | [-0.0036, 0.0009] | 0.6137 | 0.0000 | YES |
| F8_secondary_cremad_Bfull_cal | MSCR_UNGATED D vs VANILLA (cal_nll) | -0.0003 | [-0.0025, 0.0018] | 1.0000 | 0.0000 | YES |
| F8_secondary_cremad_Bfull_cal | MSCR_UNGATED R_NLL_B vs HIST_MSCR (cal_nll) | -0.0014 | [-0.0035, 0.0006] | 0.3166 | 0.0000 | YES |
| F8_secondary_cremad_Bfull_cal | MSCR_UNGATED R_D vs HIST_MSCR (cal_nll) | -0.0003 | [-0.0023, 0.0017] | 1.0000 | 0.0000 | YES |
| F9_secondary_l2_cremad_raw_cal | L2_FUSION_EP G_B vs VANILLA (raw_nll) | 0.0173 | [-0.0258, 0.0604] | 1.0000 | 1.0000 | NO |
| F9_secondary_l2_cremad_raw_cal | L2_FUSION_EP R_NLL_B vs HIST_INTACT_L2 (raw_nll) | 0.0018 | [-0.0133, 0.0169] | 1.0000 | 0.4914 | NO |
| F9_secondary_l2_cremad_raw_cal | L2_FUSION_EP R_D vs HIST_INTACT_L2 (raw_nll) | 0.0022 | [-0.0082, 0.0126] | 1.0000 | 0.1316 | NO |
| F9_secondary_l2_cremad_raw_cal | L2_FUSION_EP G_B vs VANILLA (cal_nll) | -0.0006 | [-0.0223, 0.0211] | 1.0000 | 0.9481 | NO |
| F9_secondary_l2_cremad_raw_cal | L2_FUSION_EP R_NLL_B vs HIST_INTACT_L2 (cal_nll) | 0.0012 | [-0.0077, 0.0100] | 1.0000 | 0.0258 | YES |
| F9_secondary_l2_cremad_raw_cal | L2_FUSION_EP R_D vs HIST_INTACT_L2 (cal_nll) | 0.0009 | [-0.0070, 0.0088] | 1.0000 | 0.0088 | YES |
| F9_secondary_l2_cremad_raw_cal | L2_FUSION_ALL G_B vs VANILLA (raw_nll) | 0.0128 | [-0.0327, 0.0583] | 1.0000 | 1.0000 | NO |
| F9_secondary_l2_cremad_raw_cal | L2_FUSION_ALL R_NLL_B vs HIST_INTACT_L2 (raw_nll) | -0.0027 | [-0.0189, 0.0134] | 1.0000 | 0.8564 | NO |
| F9_secondary_l2_cremad_raw_cal | L2_FUSION_ALL R_D vs HIST_INTACT_L2 (raw_nll) | 0.0007 | [-0.0122, 0.0137] | 1.0000 | 0.1673 | NO |
| F9_secondary_l2_cremad_raw_cal | L2_FUSION_ALL G_B vs VANILLA (cal_nll) | -0.0014 | [-0.0302, 0.0273] | 1.0000 | 1.0000 | NO |
| F9_secondary_l2_cremad_raw_cal | L2_FUSION_ALL R_NLL_B vs HIST_INTACT_L2 (cal_nll) | 0.0003 | [-0.0105, 0.0112] | 1.0000 | 0.0510 | NO |
| F9_secondary_l2_cremad_raw_cal | L2_FUSION_ALL R_D vs HIST_INTACT_L2 (cal_nll) | 0.0036 | [-0.0099, 0.0172] | 1.0000 | 0.7728 | NO |

### Selection diagnostics (new arms; primary cells)

| Group | n | mean ep | median ep | ep1 frac | lr dist | scale>=32 frac | pen mode |
|---|---:|---:|---:|---:|---|---:|---|
| L2_FUSION_ALL_comm_B1026_Task_A | 10 | 28.5000 | 28.0000 | 0.0000 | {'0.001': 3, '0.003': 7} | NA | 0.01 (4) |
| L2_FUSION_ALL_comm_B1026_Task_B | 10 | 62.6000 | 57.0000 | 0.0000 | {'0.001': 3, '0.003': 7} | NA | 0.01 (7) |
| L2_FUSION_ALL_comm_B8190_Task_A | 10 | 23.7000 | 15.5000 | 0.0000 | {'0.001': 3, '0.003': 7} | NA | 0.001 (8) |
| L2_FUSION_ALL_comm_B8190_Task_B | 10 | 15.5000 | 12.0000 | 0.0000 | {'0.001': 4, '0.003': 6} | NA | 0.001 (8) |
| L2_FUSION_ALL_cremad_B_full_Task_A | 15 | 6.8000 | 3.0000 | 0.2667 | {'0.001': 13, '0.003': 2} | NA | 1.0 (10) |
| L2_FUSION_ALL_cremad_B_full_Task_B | 15 | 4.5333 | 2.0000 | 0.2000 | {'0.001': 8, '0.003': 7} | NA | 1.0 (10) |
| L2_FUSION_EP_comm_B1026_Task_A | 10 | 21.2000 | 21.5000 | 0.0000 | {'0.001': 3, '0.003': 7} | NA | 0.01 (3) |
| L2_FUSION_EP_comm_B1026_Task_B | 10 | 43.0000 | 45.5000 | 0.0000 | {'0.001': 3, '0.003': 7} | NA | 1.0 (4) |
| L2_FUSION_EP_comm_B8190_Task_A | 10 | 28.7000 | 20.5000 | 0.0000 | {'0.001': 5, '0.003': 5} | NA | 0.001 (3) |
| L2_FUSION_EP_comm_B8190_Task_B | 10 | 14.1000 | 12.0000 | 0.0000 | {'0.001': 5, '0.003': 5} | NA | 0.001 (4) |
| L2_FUSION_EP_cremad_B_full_Task_A | 15 | 6.8667 | 3.0000 | 0.2667 | {'0.001': 14, '0.003': 1} | NA | 1.0 (7) |
| L2_FUSION_EP_cremad_B_full_Task_B | 15 | 9.1333 | 3.0000 | 0.0667 | {'0.001': 11, '0.003': 4} | NA | 0.1 (5) |
| MSCR_EXT_comm_B1026_Task_A | 10 | 16.0000 | 15.0000 | 0.0000 | {'0.001': 6, '0.003': 4} | 0.7000 | 64.0 (7) |
| MSCR_EXT_comm_B1026_Task_B | 10 | 34.2000 | 28.5000 | 0.0000 | {'0.001': 4, '0.003': 6} | 0.7000 | 64.0 (6) |
| MSCR_EXT_comm_B8190_Task_A | 10 | 22.8000 | 26.0000 | 0.0000 | {'0.003': 10} | 0.2000 | 2.0 (2) |
| MSCR_EXT_comm_B8190_Task_B | 10 | 12.3000 | 10.0000 | 0.0000 | {'0.001': 2, '0.003': 8} | 0.6000 | 32.0 (3) |
| MSCR_EXT_cremad_B_full_Task_A | 15 | 1.0000 | 1.0000 | 1.0000 | {'0.001': 15} | 1.0000 | 64.0 (15) |
| MSCR_EXT_cremad_B_full_Task_B | 15 | 1.0000 | 1.0000 | 1.0000 | {'0.001': 15} | 1.0000 | 64.0 (15) |
| MSCR_RELEASED_comm_B1026_Task_A | 10 | 16.6000 | 15.0000 | 0.0000 | {'0.001': 6, '0.003': 4} | 0.0000 | 0.25 (5) |
| MSCR_RELEASED_comm_B1026_Task_B | 10 | 33.8000 | 28.5000 | 0.0000 | {'0.001': 4, '0.003': 6} | 0.0000 | 0.25 (4) |
| MSCR_RELEASED_comm_B8190_Task_A | 10 | 17.1000 | 15.0000 | 0.0000 | {'0.003': 10} | 0.0000 | 8.0 (3) |
| MSCR_RELEASED_comm_B8190_Task_B | 10 | 13.1000 | 8.5000 | 0.0000 | {'0.001': 3, '0.003': 7} | 0.0000 | 0.25 (4) |
| MSCR_RELEASED_cremad_B_full_Task_A | 15 | 1.0000 | 1.0000 | 1.0000 | {'0.001': 15} | 0.0000 | 0.25 (15) |
| MSCR_RELEASED_cremad_B_full_Task_B | 15 | 1.0000 | 1.0000 | 1.0000 | {'0.001': 15} | 0.0000 | 0.25 (15) |
| MSCR_UNGATED_comm_B1026_Task_A | 10 | 16.2000 | 15.0000 | 0.0000 | {'0.001': 5, '0.003': 5} | 0.0000 | 0.25 (5) |
| MSCR_UNGATED_comm_B1026_Task_B | 10 | 30.5000 | 25.5000 | 0.0000 | {'0.001': 2, '0.003': 8} | 0.0000 | 0.25 (3) |
| MSCR_UNGATED_comm_B8190_Task_A | 10 | 17.0000 | 13.0000 | 0.0000 | {'0.001': 1, '0.003': 9} | 0.0000 | 1.0 (2) |
| MSCR_UNGATED_comm_B8190_Task_B | 10 | 11.9000 | 5.5000 | 0.0000 | {'0.001': 2, '0.003': 8} | 0.0000 | 8.0 (4) |
| MSCR_UNGATED_cremad_B_full_Task_A | 15 | 1.0000 | 1.0000 | 1.0000 | {'0.001': 15} | 0.0000 | 16.0 (15) |
| MSCR_UNGATED_cremad_B_full_Task_B | 15 | 1.0000 | 1.0000 | 1.0000 | {'0.001': 15} | 0.0000 | 16.0 (15) |

### Grid scale >= 32 selection frequencies

| Arm | Domain/budget | frac >=32 |
|---|---|---:|
| MSCR_EXT | comm_B1026_Task_A | 0.7000 |
| MSCR_EXT | comm_B1026_Task_B | 0.7000 |
| MSCR_EXT | comm_B8190_Task_A | 0.2000 |
| MSCR_EXT | comm_B8190_Task_B | 0.6000 |
| MSCR_EXT | cremad_B_full_Task_A | 1.0000 |
| MSCR_EXT | cremad_B_full_Task_B | 1.0000 |
| MSCR_RELEASED | comm_B1026_Task_A | 0.0000 |
| MSCR_RELEASED | comm_B1026_Task_B | 0.0000 |
| MSCR_RELEASED | comm_B8190_Task_A | 0.0000 |
| MSCR_RELEASED | comm_B8190_Task_B | 0.0000 |
| MSCR_RELEASED | cremad_B_full_Task_A | 0.0000 |
| MSCR_RELEASED | cremad_B_full_Task_B | 0.0000 |
| MSCR_UNGATED | comm_B1026_Task_A | 0.0000 |
| MSCR_UNGATED | comm_B1026_Task_B | 0.0000 |
| MSCR_UNGATED | comm_B8190_Task_A | 0.0000 |
| MSCR_UNGATED | comm_B8190_Task_B | 0.0000 |
| MSCR_UNGATED | cremad_B_full_Task_A | 0.0000 |
| MSCR_UNGATED | cremad_B_full_Task_B | 0.0000 |

### Calibration check

- F3_recovery_ext_cremad_Bfull_raw [MSCR_EXT R_NLL_B]: raw mean `0.0037` p_bonf `0.0001`; cal mean `0.0002` p_bonf `1.0000`.
- F4_recovery_ungated_cremad_Bfull_raw [MSCR_UNGATED R_NLL_B]: raw mean `0.0058` p_bonf `0.0051`; cal mean `-0.0014` p_bonf `0.1583`.

### Optimization/convergence groups triggering threshold

- L2_FUSION_ALL_cremad_B_full_Task_B: n=15 mean_ep=4.5333 median_ep=2.0000 ep1_frac=0.2000 lr={'0.001': 8, '0.003': 7}
- MSCR_EXT_cremad_B_full_Task_A: n=15 mean_ep=1.0000 median_ep=1.0000 ep1_frac=1.0000 lr={'0.001': 15}
- MSCR_EXT_cremad_B_full_Task_B: n=15 mean_ep=1.0000 median_ep=1.0000 ep1_frac=1.0000 lr={'0.001': 15}
- MSCR_RELEASED_cremad_B_full_Task_A: n=15 mean_ep=1.0000 median_ep=1.0000 ep1_frac=1.0000 lr={'0.001': 15}
- MSCR_RELEASED_cremad_B_full_Task_B: n=15 mean_ep=1.0000 median_ep=1.0000 ep1_frac=1.0000 lr={'0.001': 15}
- MSCR_UNGATED_cremad_B_full_Task_A: n=15 mean_ep=1.0000 median_ep=1.0000 ep1_frac=1.0000 lr={'0.001': 15}
- MSCR_UNGATED_cremad_B_full_Task_B: n=15 mean_ep=1.0000 median_ep=1.0000 ep1_frac=1.0000 lr={'0.001': 15}
- VANILLA_cremad_B_full_Task_A: n=15 mean_ep=1.0000 median_ep=1.0000 ep1_frac=1.0000 lr=NA
- VANILLA_cremad_B_full_Task_B: n=15 mean_ep=1.0000 median_ep=1.0000 ep1_frac=1.0000 lr=NA
- MSCR_FULL_cremad_B_full_Task_A: n=15 mean_ep=1.0000 median_ep=1.0000 ep1_frac=1.0000 lr=NA
- MSCR_FULL_cremad_B_full_Task_B: n=15 mean_ep=1.0000 median_ep=1.0000 ep1_frac=1.0000 lr=NA
- INTACT_L2_cremad_B_full_Task_A: n=15 mean_ep=3.8667 median_ep=2.0000 ep1_frac=0.4667 lr=NA
- INTACT_L2_cremad_B_full_Task_B: n=15 mean_ep=6.8667 median_ep=2.0000 ep1_frac=0.2000 lr=NA

## Gate 4 — noise sensitivity (historical preservation + controlled semantics)

- Status: `A3_6R_GATE4_NOISE_VERIFIED`; parity `{'epoch_lr_mismatch': 0, 'label_mismatch': 0, 'max_logits_diff': 0.0, 'max_raw_acc_diff': 0.0, 'max_raw_nll_diff': 0.0, 'n_checked': 24, 'ok': True}`; counts `360/360`.

### D_arch and slopes by condition (raw NLL; seed-level df=4; nominal 95% CI in summaries)

| Condition | D_arch sigma0 | D_arch sigma1 | D_arch sigma2 | slope sigma{0,1,2} | drop sigma2-sigma0 |
|---|---:|---:|---:|---:|---:|
| HIST | 0.2956  p_bonf=0.0006 | 0.1695  p_bonf=0.0000 | 0.0307  p_bonf=0.0222 | -0.1325  p_bonf=0.0015 | -0.2649  p_bonf=0.0015 |
| OCC_SHARED | 0.2956  p_bonf=0.0006 | 0.1700  p_bonf=0.0086 | 0.0483  p_bonf=0.0036 | -0.1237  p_bonf=0.0017 | -0.2473  p_bonf=0.0017 |
| IMG_SHARED | 0.2956  p_bonf=0.0006 | 0.1891  p_bonf=0.0005 | -0.0031  p_bonf=0.8348 | -0.1494  p_bonf=0.0005 | -0.2988  p_bonf=0.0005 |
| STDVAR | 0.2956  p_bonf=0.0006 | 0.1870  p_bonf=0.0005 | 0.0448  p_bonf=0.0104 | -0.1254  p_bonf=0.0014 | -0.2508  p_bonf=0.0014 |
- Historical full 5-sigma slope `-0.1388` (nominal CI `[-0.17666839967148928, -0.10095852438791024]`, p_bonf `0.0005`); full drop `-0.2649`.

### F10/F11 noise families

| Family | Contrast | mean | Bonf 95% CI | p_two_bonf | TOST p_bonf | equiv |
|---|---|---:|---|---:|---:|---|
| F10_noise_conditions | OCC_SHARED - HIST delta_D_sigma1.0 | 0.0006 | [-0.1913, 0.1924] | 1.0000 | 1.0000 | NO |
| F10_noise_conditions | OCC_SHARED - HIST delta_D_sigma2.0 | 0.0176 | [-0.0180, 0.0532] | 0.4914 | 1.0000 | NO |
| F10_noise_conditions | OCC_SHARED - HIST delta_slope_012 | 0.0088 | [-0.0090, 0.0266] | 0.4914 | 1.0000 | NO |
| F10_noise_conditions | IMG_SHARED - HIST delta_D_sigma1.0 | 0.0196 | [-0.0683, 0.1075] | 1.0000 | 1.0000 | NO |
| F10_noise_conditions | IMG_SHARED - HIST delta_D_sigma2.0 | -0.0338 | [-0.1375, 0.0699] | 1.0000 | 1.0000 | NO |
| F10_noise_conditions | IMG_SHARED - HIST delta_slope_012 | -0.0169 | [-0.0688, 0.0349] | 1.0000 | 1.0000 | NO |
| F10_noise_conditions | STDVAR - HIST delta_D_sigma1.0 | 0.0176 | [-0.0972, 0.1324] | 1.0000 | 1.0000 | NO |
| F10_noise_conditions | STDVAR - HIST delta_D_sigma2.0 | 0.0141 | [-0.0210, 0.0493] | 0.8458 | 1.0000 | NO |
| F10_noise_conditions | STDVAR - HIST delta_slope_012 | 0.0071 | [-0.0105, 0.0246] | 0.8458 | 1.0000 | NO |
| F11_noise_semantics | IMG_SHARED - OCC_SHARED delta_D_sigma1.0 | 0.0191 | [-0.2154, 0.2535] | 1.0000 | 1.0000 | NO |
| F11_noise_semantics | IMG_SHARED - OCC_SHARED delta_D_sigma2.0 | -0.0514 | [-0.1185, 0.0157] | 0.1229 | 1.0000 | NO |
| F11_noise_semantics | IMG_SHARED - OCC_SHARED delta_slope_012 | -0.0257 | [-0.0593, 0.0078] | 0.1229 | 1.0000 | NO |
| F11_noise_semantics | STDVAR - OCC_SHARED delta_D_sigma1.0 | 0.0170 | [-0.1636, 0.1976] | 1.0000 | 1.0000 | NO |
| F11_noise_semantics | STDVAR - OCC_SHARED delta_D_sigma2.0 | -0.0035 | [-0.0192, 0.0123] | 1.0000 | 0.3442 | NO |
| F11_noise_semantics | STDVAR - OCC_SHARED delta_slope_012 | -0.0017 | [-0.0096, 0.0061] | 1.0000 | 0.0211 | YES |

- Attenuation decision: `{'ATTENUATION_PERSISTS': True, 'HIST_attenuation_holds': True, 'IMAGE_SEMANTICS_DIFFER': False, 'OCC_SHARED_attenuation_holds': True, 'VARIANCE_INFLATION_CONTRIBUTES': False, 'verdict': 'ATTENUATION_PERSISTS'}`

### Accuracy / optimization by condition and sigma

| Condition | Group | n | mean raw acc | mean ep | ep1 frac | lr dist | mean train-val NLL gap |
|---|---|---:|---:|---:|---:|---|---:|
| HIST | Task=Task_A|Model=CONCAT|sigma=0.0 | 10 | 0.9487 | 16.1000 | 0.0000 | {'0.001': 5, '0.003': 5} | NA |
| HIST | Task=Task_A|Model=CONCAT|sigma=1.0 | 10 | 0.8532 | 2.4000 | 0.0000 | {'0.003': 10} | NA |
| HIST | Task=Task_A|Model=CONCAT|sigma=2.0 | 10 | 0.6227 | 1.4000 | 0.6000 | {'0.003': 10} | NA |
| HIST | Task=Task_A|Model=NL_ADD|sigma=0.0 | 10 | 0.9439 | 8.8000 | 0.0000 | {'0.001': 1, '0.003': 9} | NA |
| HIST | Task=Task_A|Model=NL_ADD|sigma=1.0 | 10 | 0.8152 | 2.6000 | 0.0000 | {'0.003': 10} | NA |
| HIST | Task=Task_A|Model=NL_ADD|sigma=2.0 | 10 | 0.6014 | 1.0000 | 1.0000 | {'0.003': 10} | NA |
| HIST | Task=Task_B|Model=CONCAT|sigma=0.0 | 10 | 0.9418 | 7.2000 | 0.0000 | {'0.001': 7, '0.003': 3} | NA |
| HIST | Task=Task_B|Model=CONCAT|sigma=1.0 | 10 | 0.8564 | 2.5000 | 0.0000 | {'0.001': 2, '0.003': 8} | NA |
| HIST | Task=Task_B|Model=CONCAT|sigma=2.0 | 10 | 0.6428 | 1.9000 | 0.1000 | {'0.003': 10} | NA |
| HIST | Task=Task_B|Model=NL_ADD|sigma=0.0 | 10 | 0.7426 | 4.1000 | 0.0000 | {'0.003': 10} | NA |
| HIST | Task=Task_B|Model=NL_ADD|sigma=1.0 | 10 | 0.6758 | 1.8000 | 0.2000 | {'0.003': 10} | NA |
| HIST | Task=Task_B|Model=NL_ADD|sigma=2.0 | 10 | 0.5707 | 1.0000 | 1.0000 | {'0.003': 10} | NA |
| IMG_SHARED | Task=Task_A|Model=CONCAT|sigma=0.0 | 10 | 0.9487 | 16.1000 | 0.0000 | {'0.001': 5, '0.003': 5} | 0.1085 |
| IMG_SHARED | Task=Task_A|Model=CONCAT|sigma=1.0 | 10 | 0.7305 | 1.1000 | 0.9000 | {'0.001': 6, '0.003': 4} | 0.3645 |
| IMG_SHARED | Task=Task_A|Model=CONCAT|sigma=2.0 | 10 | 0.5662 | 1.0000 | 1.0000 | {'0.001': 10} | 0.3641 |
| IMG_SHARED | Task=Task_A|Model=NL_ADD|sigma=0.0 | 10 | 0.9439 | 8.8000 | 0.0000 | {'0.001': 1, '0.003': 9} | 0.1138 |
| IMG_SHARED | Task=Task_A|Model=NL_ADD|sigma=1.0 | 10 | 0.7546 | 1.3000 | 0.7000 | {'0.003': 10} | 0.3800 |
| IMG_SHARED | Task=Task_A|Model=NL_ADD|sigma=2.0 | 10 | 0.5679 | 1.0000 | 1.0000 | {'0.001': 7, '0.003': 3} | 0.3991 |
| IMG_SHARED | Task=Task_B|Model=CONCAT|sigma=0.0 | 10 | 0.9418 | 7.2000 | 0.0000 | {'0.001': 7, '0.003': 3} | 0.0893 |
| IMG_SHARED | Task=Task_B|Model=CONCAT|sigma=1.0 | 10 | 0.7896 | 1.6000 | 0.4000 | {'0.001': 6, '0.003': 4} | 0.4175 |
| IMG_SHARED | Task=Task_B|Model=CONCAT|sigma=2.0 | 10 | 0.5612 | 1.0000 | 1.0000 | {'0.001': 7, '0.003': 3} | 0.3944 |
| IMG_SHARED | Task=Task_B|Model=NL_ADD|sigma=0.0 | 10 | 0.7426 | 4.1000 | 0.0000 | {'0.003': 10} | 0.1395 |
| IMG_SHARED | Task=Task_B|Model=NL_ADD|sigma=1.0 | 10 | 0.6580 | 1.3000 | 0.7000 | {'0.003': 10} | 0.2836 |
| IMG_SHARED | Task=Task_B|Model=NL_ADD|sigma=2.0 | 10 | 0.5574 | 1.0000 | 1.0000 | {'0.001': 2, '0.003': 8} | 0.3934 |
| OCC_SHARED | Task=Task_A|Model=CONCAT|sigma=0.0 | 10 | 0.9487 | 16.1000 | 0.0000 | {'0.001': 5, '0.003': 5} | 0.1085 |
| OCC_SHARED | Task=Task_A|Model=CONCAT|sigma=1.0 | 10 | 0.8518 | 2.4000 | 0.0000 | {'0.003': 10} | 0.3228 |
| OCC_SHARED | Task=Task_A|Model=CONCAT|sigma=2.0 | 10 | 0.6286 | 1.5000 | 0.5000 | {'0.003': 10} | 0.3309 |
| OCC_SHARED | Task=Task_A|Model=NL_ADD|sigma=0.0 | 10 | 0.9439 | 8.8000 | 0.0000 | {'0.001': 1, '0.003': 9} | 0.1138 |
| OCC_SHARED | Task=Task_A|Model=NL_ADD|sigma=1.0 | 10 | 0.8193 | 2.7000 | 0.0000 | {'0.003': 10} | 0.3571 |
| OCC_SHARED | Task=Task_A|Model=NL_ADD|sigma=2.0 | 10 | 0.6041 | 1.0000 | 1.0000 | {'0.003': 10} | 0.2316 |
| OCC_SHARED | Task=Task_B|Model=CONCAT|sigma=0.0 | 10 | 0.9418 | 7.2000 | 0.0000 | {'0.001': 7, '0.003': 3} | 0.0893 |
| OCC_SHARED | Task=Task_B|Model=CONCAT|sigma=1.0 | 10 | 0.8593 | 3.6000 | 0.0000 | {'0.003': 10} | 0.2949 |
| OCC_SHARED | Task=Task_B|Model=CONCAT|sigma=2.0 | 10 | 0.6306 | 1.6000 | 0.4000 | {'0.003': 10} | 0.3391 |
| OCC_SHARED | Task=Task_B|Model=NL_ADD|sigma=0.0 | 10 | 0.7426 | 4.1000 | 0.0000 | {'0.003': 10} | 0.1395 |
| OCC_SHARED | Task=Task_B|Model=NL_ADD|sigma=1.0 | 10 | 0.6695 | 1.8000 | 0.2000 | {'0.003': 10} | 0.2963 |
| OCC_SHARED | Task=Task_B|Model=NL_ADD|sigma=2.0 | 10 | 0.5754 | 1.0000 | 1.0000 | {'0.003': 10} | 0.2240 |
| STDVAR | Task=Task_A|Model=CONCAT|sigma=0.0 | 10 | 0.9487 | 16.1000 | 0.0000 | {'0.001': 5, '0.003': 5} | 0.1085 |
| STDVAR | Task=Task_A|Model=CONCAT|sigma=1.0 | 10 | 0.8490 | 2.2000 | 0.0000 | {'0.003': 10} | 0.3094 |
| STDVAR | Task=Task_A|Model=CONCAT|sigma=2.0 | 10 | 0.6359 | 1.6000 | 0.4000 | {'0.003': 10} | 0.3223 |
| STDVAR | Task=Task_A|Model=NL_ADD|sigma=0.0 | 10 | 0.9439 | 8.8000 | 0.0000 | {'0.001': 1, '0.003': 9} | 0.1138 |
| STDVAR | Task=Task_A|Model=NL_ADD|sigma=1.0 | 10 | 0.8202 | 2.5000 | 0.0000 | {'0.003': 10} | 0.3537 |
| STDVAR | Task=Task_A|Model=NL_ADD|sigma=2.0 | 10 | 0.6049 | 1.0000 | 1.0000 | {'0.003': 10} | 0.2034 |
| STDVAR | Task=Task_B|Model=CONCAT|sigma=0.0 | 10 | 0.9418 | 7.2000 | 0.0000 | {'0.001': 7, '0.003': 3} | 0.0893 |
| STDVAR | Task=Task_B|Model=CONCAT|sigma=1.0 | 10 | 0.8601 | 2.4000 | 0.0000 | {'0.003': 10} | 0.2945 |
| STDVAR | Task=Task_B|Model=CONCAT|sigma=2.0 | 10 | 0.6416 | 1.6000 | 0.4000 | {'0.003': 10} | 0.3140 |
| STDVAR | Task=Task_B|Model=NL_ADD|sigma=0.0 | 10 | 0.7426 | 4.1000 | 0.0000 | {'0.003': 10} | 0.1395 |
| STDVAR | Task=Task_B|Model=NL_ADD|sigma=1.0 | 10 | 0.6697 | 1.8000 | 0.2000 | {'0.003': 10} | 0.2818 |
| STDVAR | Task=Task_B|Model=NL_ADD|sigma=2.0 | 10 | 0.5711 | 1.0000 | 1.0000 | {'0.003': 10} | 0.1956 |
