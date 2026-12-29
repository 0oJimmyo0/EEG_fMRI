# ICME-R12H Task 1 — Teacher Recoverability and Known-Risk References
- Status: **PASS** (98/98 checks).
- Synthetic targets only; no real fMRI target values used; no allocation preference assumed.

## Feature-latent recoverability R² (mean centered ROI R², 23 participants × 120 frames)
| Teacher | Mapping | C1 | C2 | F1 | F2 | Union |
|---|---|---:|---:|---:|---:|---:|
| common_balanced | shared | 0.264454 | 0.262941 | 0.255173 | 0.253809 | 1.000000 |
| common_balanced | participant_varying | 0.284031 | 0.304574 | 0.309998 | 0.311822 | 1.000000 |
| C1_planted | shared | 1.000000 | 0.054185 | 0.027049 | 0.015866 | 1.000000 |
| C1_planted | participant_varying | 1.000000 | 0.104065 | 0.095441 | 0.076616 | 1.000000 |
| F1_planted | shared | 0.018309 | 0.023884 | 1.000000 | 0.019975 | 1.000000 |
| F1_planted | participant_varying | 0.078304 | 0.075405 | 1.000000 | 0.080319 | 1.000000 |

## Oracle known-risk reference (population; 20 deterministic reference draws)
| Condition | Zero NMSE | Training-mean NMSE | Oracle signal-predictor NMSE | Oracle improvement vs zero | vs train-mean |
|---|---:|---:|---:|---:|---:|
| null_correlated | 1.001232 | 0.999339 | 1.001232 | 0.000000 | -0.001893 |
| common_balanced|shared|correlated|weak | 1.001126 | 0.999403 | 0.910618 | 0.090508 | 0.088785 |
| common_balanced|shared|correlated|moderate | 1.002247 | 1.000963 | 0.676514 | 0.325734 | 0.324449 |
| common_balanced|shared|correlated|strong | 1.004825 | 1.004148 | 0.354635 | 0.650190 | 0.649514 |
| C1_planted|shared|correlated|weak | 1.008129 | 1.006400 | 0.913930 | 0.094199 | 0.092470 |
| C1_planted|shared|correlated|moderate | 1.024001 | 1.022670 | 0.702372 | 0.321629 | 0.320297 |
| C1_planted|shared|correlated|strong | 1.044945 | 1.044168 | 0.410441 | 0.634504 | 0.633727 |
| F1_planted|shared|correlated|weak | 1.004074 | 1.002348 | 0.914667 | 0.089406 | 0.087681 |
| F1_planted|shared|correlated|moderate | 1.010922 | 1.009590 | 0.708189 | 0.302733 | 0.301401 |
| F1_planted|shared|correlated|strong | 1.020522 | 1.019721 | 0.426242 | 0.594279 | 0.593479 |
| null_iid | 1.000363 | 1.000000 | 1.000363 | 0.000000 | -0.000363 |
| common_balanced|participant_varying|correlated|weak | 1.001662 | 0.999940 | 0.910325 | 0.091337 | 0.089615 |
| common_balanced|participant_varying|correlated|moderate | 1.003957 | 1.002681 | 0.672360 | 0.331597 | 0.330321 |
| common_balanced|participant_varying|correlated|strong | 1.007709 | 1.007052 | 0.344762 | 0.662947 | 0.662290 |
| C1_planted|participant_varying|correlated|weak | 1.006671 | 1.004946 | 0.912293 | 0.094378 | 0.092653 |
| C1_planted|participant_varying|correlated|moderate | 1.019718 | 1.018416 | 0.687839 | 0.331879 | 0.330577 |
| C1_planted|participant_varying|correlated|strong | 1.037260 | 1.036552 | 0.374996 | 0.662264 | 0.661556 |
| F1_planted|participant_varying|correlated|weak | 1.003415 | 1.001694 | 0.912367 | 0.091048 | 0.089327 |
| F1_planted|participant_varying|correlated|moderate | 1.007960 | 1.006663 | 0.688913 | 0.319047 | 0.317751 |
| F1_planted|participant_varying|correlated|strong | 1.012732 | 1.012022 | 0.377595 | 0.635137 | 0.634427 |
| common_balanced|shared|iid|weak | 1.000989 | 1.000660 | 0.910494 | 0.090495 | 0.090166 |
| common_balanced|shared|iid|moderate | 1.002731 | 1.002487 | 0.676634 | 0.326097 | 0.325853 |
| common_balanced|shared|iid|strong | 1.005593 | 1.005466 | 0.354715 | 0.650878 | 0.650751 |
| C1_planted|shared|iid|weak | 1.006785 | 1.006452 | 0.912956 | 0.093829 | 0.093496 |
| C1_planted|shared|iid|moderate | 1.022487 | 1.022227 | 0.701513 | 0.320975 | 0.320715 |
| C1_planted|shared|iid|strong | 1.043591 | 1.043434 | 0.410016 | 0.633575 | 0.633419 |
| F1_planted|shared|iid|weak | 1.002988 | 1.002655 | 0.913972 | 0.089017 | 0.088683 |
| F1_planted|shared|iid|moderate | 1.009767 | 1.009505 | 0.707765 | 0.302002 | 0.301741 |
| F1_planted|shared|iid|strong | 1.019546 | 1.019386 | 0.426028 | 0.593518 | 0.593358 |
| common_balanced|participant_varying|iid|weak | 1.001487 | 1.001158 | 0.910063 | 0.091424 | 0.091095 |
| common_balanced|participant_varying|iid|moderate | 1.004363 | 1.004121 | 0.672366 | 0.331997 | 0.331754 |
| common_balanced|participant_varying|iid|strong | 1.008369 | 1.008245 | 0.344825 | 0.663544 | 0.663420 |
| C1_planted|participant_varying|iid|weak | 1.005375 | 1.005043 | 0.911558 | 0.093816 | 0.093485 |
| C1_planted|participant_varying|iid|moderate | 1.018277 | 1.018024 | 0.687348 | 0.330930 | 0.330677 |
| C1_planted|participant_varying|iid|strong | 1.035982 | 1.035842 | 0.374921 | 0.661061 | 0.660920 |
| F1_planted|participant_varying|iid|weak | 1.002325 | 1.001993 | 0.912129 | 0.090196 | 0.089864 |
| F1_planted|participant_varying|iid|moderate | 1.006905 | 1.006651 | 0.689152 | 0.317753 | 0.317499 |
| F1_planted|participant_varying|iid|strong | 1.011984 | 1.011844 | 0.377893 | 0.634091 | 0.633951 |
