# A3-10B Scientific Report — Matched Abstract Supervision, Concrete Support & Loss Mass

**Date:** 2026-12-28  
**Protocol SHA-256:** `10bf6dc12e2342193a02c23160af001e1fd248946e3a7eba7f76ec35f888ce16`  
**Schedule Extension SHA-256:** `dd49b61494df3760dbe3d84792a5038a5a1f7e65922d32fef1ef514416234f2f`  
**Status:** `A3_10B_VERIFY_VERIFIED` — **STOP after A3-10B** (no redesign or publication verdict).  

## 1. Execution Summary
- Grid: `k=[1,10,170]`, `alpha=[0.01,0.10]`, `up/down`, `C/T`, 5 seeds `[42,1027,3407,67,666]`, 3 assignments.
- Runs: `360` FUSE2 + `360` ADD2 primary (`k10_shape_matched_v1`) + `120` FUSE2 sensitivity (`k10_orig_rr_a3_10a`) = **`840` runs** (`16,800` epochs).
- Model/training: exact `ArmModel`, AdamW `lr=0.001`, `wd=1e-4`, fixed `20` epochs, `170` updates × `(160 bg + 16 dist)`, stream-local weighted means, no cross-stream normalization, no selection/calibration/tuning.
- Measured training CPU: **`4.2698` core-hours** (`15371.2` s) / `5.0` core-hour cap; GPU `0`.

## 2. Primary FUSE2 Effects (`M(k, alpha)`, epoch 20, df=9, Holm-3)
- **H1** (`M(170, 0.10) - M(10, 0.10) > 0`): **`+0.09979`**, 95% CI `[+0.08189, +0.11769]`, `t(9)=+12.611`, `p_raw=2.5190e-07`, `p_Holm=7.5571e-07`, `p_signflip=0.000977`, reject=`True`, >5pp ref=`True`, LOSO reject=`10/10`.
- **H2** (`M(10, 0.10) - M(10, 0.01) > 0`): **`+0.07948`**, 95% CI `[+0.05802, +0.10094]`, `t(9)=+8.380`, `p_raw=7.6266e-06`, `p_Holm=1.5253e-05`, `p_signflip=0.000977`, reject=`True`, >5pp ref=`True`, LOSO reject=`10/10`.
- **H3** (`[M(170, 0.10) - M(170, 0.01)] - [M(10, 0.10) - M(10, 0.01)] two-sided`): **`-0.00542`**, 95% CI `[-0.03187, +0.02104]`, `t(9)=-0.463`, `p_raw=6.5420e-01`, `p_Holm=6.5420e-01`, `p_signflip=0.640625`, reject=`False`, >5pp ref=`False`, LOSO reject=`0/10`.

## 3. Controls & Runtime Certificates
- Paired initialization exact (encoder / full state): `True` / `True`
- Runtime stream mass checks exact: `True` (`max_bg_mass_sum_err=2.220e-16`)
- ADD2 max aggregate `U`: `-1.52754e-05` (bound `<=0`); max block NLL violation: `0.000e+00`
- Max state identity residual: `2.665e-15`

## 4. Detailed Tables & Artifacts
- [A3_10B_PRIMARY_TABLES.md](A3_10B_PRIMARY_TABLES.md)
- [A3_10B_TRANSFER_DIAGNOSTICS.md](A3_10B_TRANSFER_DIAGNOSTICS.md)
- [A3_10B_INDEPENDENT_VERIFICATION_REPORT.md](A3_10B_INDEPENDENT_VERIFICATION_REPORT.md)
- [A3_10B_SCHEDULE_VERIFICATION_REPORT.md](A3_10B_SCHEDULE_VERIFICATION_REPORT.md)
- **STOP after A3-10B.** No redesign, publication verdict, ICME, or Paper B.
