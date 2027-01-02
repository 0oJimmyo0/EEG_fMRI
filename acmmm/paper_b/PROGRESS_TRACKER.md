# PROGRESS_TRACKER.md — ACM MM Paper B PB-NEURO-3A (COMPLETE_VERIFIED; STOP after PB-NEURO-3A)
**Stage:** PB-NEURO-3A Disagreement-Only Selective Correction with Asymmetric Risk (full HMC 90/20/20; exact 2C reuse for final B/A/C/H; leakage-safe outer 3-fold OOF `B_f`/`A_f`; matched 7,491p 3-class MLP; GRU primary + TCN replication; 2C clarification note).
**Status:** **COMPLETE_VERIFIED** (zero-import verifier `15608693` `all_passed=true` 7/7 checks, 8/8 mutations rejected; primary `SEL_M_A−B` GRU `+0.0014 [-0.0003,+0.0032]`, TCN `+0.0003 [-0.0013,+0.0019]`; all 4 Holm-4 mechanism contrasts `1.0000` on both backbones).
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Reuse & headroom | Exact 2C parity, `A/C vs B` oracle headroom | COMPLETE | Parity `0.0`; oracle `+0.0139/+0.0396` (GRU), `+0.0152/+0.0384` (TCN) |
| 2. OOF & selective MLP | Outer 3-fold `B_f`/`A_f`, 82-d 7,491p, `λ∈{1,1.5,2}` | COMPLETE | `max_oof_b_diff=0.0`, `max_pref_feat/q=0.0`, `SEL_M_A` prec `0.505` (GRU) |
| 3. 2C clarification | Pooled vs part-mean ECE, exact net partition | COMPLETE | `PB_NEURO2C_CLARIFICATION_NOTE.md` (historical 2C untouched) |
| 4. Verify & closeout | Zero-import verify, 8/8 muts, receipts, report, push | COMPLETE | `0.0` metric/boot err; `0.2206/35` GPU-h; `0.481/35 GiB` priv |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-NEURO-2C (COMPLETE_VERIFIED; STOP after PB-NEURO-2C)
**Stage:** PB-NEURO-2C Strong Expert Training, Calibration & Multimodal Correction Mechanism Isolation (full HMC 90/20/20; nested 3-fold outer 30/30/30 & inner 45/15 early stopping; fold-disjoint temp scaling; raw/cal 8 arms + 24 ablations; GRU primary + TCN replication).
**Status:** **COMPLETE_VERIFIED** (independent verifier `15607795` `all_passed=true` 8/8 checks, 8/8 mutations rejected; 5/5 jobs `0:0`; primary `cal MG−WAVG` GRU `-0.0003 [-0.0031,+0.0024]`, TCN `-0.0002 [-0.0024,+0.0019]`; `add_dis_conf−G` GRU `+0.0012` Holm-8 `0.0084`, NLL `0.4963`).
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Strong experts | Nested 45/15 inner early stop, 60 outer refit, 90/20 final | COMPLETE | Exact 1B parity (`C` 0.7393, `GRU` 0.7533, `TCN` 0.7552) |
| 2. Calibration & controls | Disjoint temp scaling, raw/cal `C/H/AVG/WAVG/G/U/MG/MU` | COMPLETE | `max_temp_diff=0.0`, `NLL` `0.626→0.508` (`GRU`), `MG−WAVG` null |
| 3. Mechanism isolation | 12 new ablations × `MG`/`MU` × `GRU`/`TCN`, zero indirect leak | COMPLETE | `add_dis_conf−G` `+0.0012` Holm `0.0084`; `no_probs`/`no_EMG` improve |
| 4. Harmful correction | Stratifications, persistence, selectivity curves (`τ=1.01`) | COMPLETE | Net gain on transitions only; prec `0.48` vs `WAVG` `0.49–0.50` |
| 5. Verify/resources/closeout | Zero-import verify, 8/8 muts, receipts, report, push | COMPLETE | `0.0` temp/metric/boot/wavg err; `3.4656/30` GPU-h; `2.13/30 GiB` |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-NEURO-2B (COMPLETE_VERIFIED; STOP after PB-NEURO-2B)
**Stage:** PB-NEURO-2B Multimodal Evidence-Conditioned Temporal Correction (full HMC 90/20/20; symmetric 3-fold head-level cross-fitting; matched 8,674-param correction gate; GRU primary + TCN replication; 3 ckpts × 5 paired seeds).
**Status:** **COMPLETE_VERIFIED** (independent verifier `15607671` `all_passed=true` 9/9 checks, 6/6 mutations rejected; primary `MU−H` GRU `+0.0050 [+0.0002,+0.0095]`, TCN `+0.0108 [+0.0052,+0.0158]`; multimodal `MU−U` GRU `+0.0022` Holm `0.1176`, TCN `+0.0032` Holm `0.0384`).
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Recoverable errors | Legacy/MLP × GRU/TCN, oracle switch, stage/stability/trans | COMPLETE | Oracle headroom `+0.0473` (MLP×GRU), `+0.0509` (MLP×TCN) |
| 2. Cross-fitted experts | Symmetric 3-fold (30/30/30), fold-local std, fixed schedules | COMPLETE | 15 bundles, `max_std_diff=0.0`, `max_exp_diff=4.05e-6` |
| 3–4. Correction arms | Matched 8,674p gate, 10 arms × GRU/TCN, val-only grid | COMPLETE | `MG` 0.7569 / `MU` 0.7577 (GRU); `MG` 0.7580 / `MU` 0.7575 (TCN) |
| 5. Eval & operating | Bootstrap, Holm-4, error corr, 1B operating curves | COMPLETE | `MU−AVG` +0.0020 (GRU) / +0.0040 (TCN); residual mismatch disclosed |
| 6. Verify/resources/closeout | Zero-import verify, 6/6 muts, receipts, report, push | COMPLETE | `0.0` metric/boot/op err; `2.1506/20` GPU-h; `0.568/25 GiB` priv |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-NEURO-1B (COMPLETE_VERIFIED; STOP after PB-NEURO-1B)
**Stage:** PB-NEURO-1B Temporal Evidence Characterization & Strong Causal Baselines (full HMC 90/20/20; 40 new linear probes Task1/2; 60 neural/MLP + 15 Markov; 15 principal operating arms; 3 ckpts x 5 paired seeds).
**Status:** **COMPLETE_VERIFIED** (independent verifier v2 `15606873` `all_passed=true` 9/9 checks, 6/6 mutations rejected; primary mechanism F1 `+0.0013 [-0.0028,+0.0055]`; primary baseline M−GRU `-0.0006 [-0.0073,+0.0072]`).
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Attribution | fixed-mask 10 arms, add-one/LOO, stable/transition/stage, Holm-8 | COMPLETE | primary mech F1/NLL CI includes0; add EEG/EOG/EMG & leave-out noECG significant |
| 2. Temporal range | K=1..32 joint/individual + common support + saturation | COMPLETE | joint for K32−K0 `+0.0139`, K32−K16 null; support 14,646 epochs |
| 3. Causal baselines | GRU/TCN/Attention/Markov/MLP + reuse 1A, params/cost | COMPLETE | val-selected GRU; M−GRU null; dev F1 GRU .7533, TCN .7552, M .7527 |
| 4. Operating curves | corrected valid overlap targets, dev FCR/residual/coverage, decomposition | COMPLETE | 5 targets, 75 arm-target points exact; systematic residual positive |
| 5. Verify/resources/closeout | independent predictions/metrics/operating/mutations + receipts | COMPLETE | 0.0 metric/selection errors; `1.1417` GPU-h incl failures; `0.510 GiB` priv |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-NEURO-0 + PB-NEURO-1A (COMPLETE_VERIFIED; STOP after PB-NEURO-1A)
**Stage:** PB-NEURO-0 HMC recovery inventory + PB-NEURO-1A full nonsealed HMC temporal retention experiment (90/20/20; 117,227 epochs; 3 historical checkpoints x 5 paired probe seeds; 8 arms legacy/E/C/P/H/F/S/M).
**Status:** **COMPLETE_VERIFIED** (`PB-NEURO-0` 21/21 PASSED; extraction parity `0.0`/`5.96e-7`; independent verifier v3 `all_passed=true` 10/10, 4/4 mutations rejected; primary M−S `+0.00427 [-0.000606,+0.009277]` CI includes zero).
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 0. Recovery audit | Raw receipts, cache, partition, norm, chronology, checkpoints | COMPLETE | `21/21`, 390/390 raw SHA, 117,227 epochs, 0 gaps, 21 sealed untouched |
| 1. Extraction | Frozen eval-mode 4x128 embeddings + logits x 3 ckpts | COMPLETE | CMJ-0C2 parity `0.0`, CMJ-0B legacy diff `5.96e-7`/0 argmax |
| 2. Probe comparison | 90 models, 15 paired runs/arm, validation-only selection | COMPLETE | M F1 `0.7527`, S `0.7484`; M−S CI crosses 0 |
| 3. Transitions/sensitivity | Stable/transition, short runs, delays, matched-FCR | COMPLETE | M/S lower false changes but lower exact recall; full tables/results |
| 4. Verification | Independent chronology/prefix/norm/gate/metrics/mutations | COMPLETE | v3 `all_passed=true`, max metric/boot err `0.0`; v1/v2 failures preserved |
| 5. Closeout | Report, accounting, governance, push, clean local=remote | COMPLETE | `0.1922` GPU-h, `0.762 GiB` priv, `~0.74 MB` pub |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-S2D0-R3V-R (COMPLETE_VERIFIED; STOP after PB-S2D0-R3V-R)
**Stage:** PB-S2D0-R3V-R Independent Verification Repair (`20/20` configs, `60,683` temporal eval seqs, `11/11` genuine artifact-copy mutations, `H_conf`/`H`/`surv` numerical audit).
**Status:** **COMPLETE_VERIFIED** (`all_passed=true`, `m_err=0.0`, `nll_err=0.0`, `d0=1.78e-15`, `boot=0.0`, `11/11` genuine muts); freeze `312d569...`; `0.3336/5.0` GPU-h.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Full zero-import replay | `20/20` ckpts, `ema`+`bm_surv`, 10 ops, 7 regs, 6 arms | COMPLETE | `60,683` seqs, `0.00e+00` (`S2B1_H_ecep` disclosed unverified) |
| 2. Genuine mutations | Real copied artifacts, rerun validation path | COMPLETE | `11/11` rejected for intended reasons |
| 3. Numerical audit | `H_conf−H`, `H_conf−surv`, `H−surv`, raw+EMA+BM | COMPLETE | `H_conf−H` `ema/bm sel_f1`: `+0.0057/+0.0053` |
| 4. Closeout | Report, accounting, trackers, push | COMPLETE | `0.3336` GPU-h, `<1.0 MiB` pub |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-S2D0-R3V (COMPLETE_VERIFIED; preserved; verified by pbs2d0r3vr/)
**Stage:** PB-S2D0-R3V Verification Repair & Matched Operating-Point Audit (WEAR `sbj_1..17`, `20` configs, `7` regimes, `EMA`/`BM_surv`, `op_5pct`/`op_10pct`/`fp_b10..100`, R3 errata).
**Status:** **COMPLETE_VERIFIED** (verifier executes `20/20` ckpts, `4,165` seqs: `all_passed=true`, `f1=0.0`, `nll=2.21e-13`, `boot=0.0`, `11/11` muts); freeze `007e414...`; `0.7694/15.0` GPU-h.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Full ckpt replay/regen | `4` replay + `16` regen, execute `20/20` in verifier | COMPLETE | `r3_f1_d=0.0`, `4,165` seqs, `11/11` muts |
| 2. R3 additive errata | `pf_const_alpha` `d=0`, W/T/L dir, joint intersect | COMPLETE | `1/20` ca fix, `28` W/T/L, `H−H_asym=0/20` |
| 3. Matched op-point audit | `op_5pct/10pct` + `fp_b10..100`, EMA & BM | COMPLETE | Strict `1–7/20` feas; `fp_b20..100` `20/20`, eval diverges |
| 4–5. Verify & closeout | Report, accounting, trackers, push | COMPLETE | `65.38 MiB` priv, `<5.0 MiB` pub |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-S2D0-R3 (COMPLETE_VERIFIED; preserved; errata in pbs2d0r3v/)
**Stage:** PB-S2D0-R3 Matched Mechanism Identification & Verification (WEAR `sbj_1..17`, `20` configs, `7` regimes, `11` ablations, EMA + BM_surv, R2 errata).
**Status:** **COMPLETE_VERIFIED** (verifier executes saved ckpts: `all_passed=true`, `exec_gate_err=9.38e-05`, `f1=0.0`, `boot=0.0`, `8/8` muts); freeze `93c0dca...`; `0.5594/15.0` GPU-h.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1–2. R2 errata & replay | Fix `H > D` ranking error, preserve R2 | COMPLETE | `CMJ_PBS2D0R2_ERRATA.json` |
| 3–6. 11 ablations & temporal | `H/D/asym/in/hidden/cap/noS/noAge/noTime/conf/shuf`, EMA/BM | COMPLETE | Sym OOF `+0.0379`, pred-space `+0.0125`, `noTime=+0.0001` |
| 7–8. Verify & closeout | Exec saved ckpts, `8/8` muts, report, push | COMPLETE | `all_passed=true`, `105 MiB` priv, `1.6 MiB` pub |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-S2D0-R2 (COMPLETE_VERIFIED; preserved; errata in pbs2d0r3/)
**Stage:** PB-S2D0-R2 Symmetric Cross-Fitting & Utility Learning Repair (WEAR `sbj_1..17`, `20` configs, `7` regimes, strict fold-local norm/IMU/src/Surv/temps).
**Status:** **COMPLETE_VERIFIED** (verifier `all_passed=true`, `f1=0.0`, `boot=0.0`, `7/7` muts); freeze `ce56088a...`, fix `7de9631`; `0.4117/20.0` GPU-h incl. failed/cancelled.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1–3. Symmetric OOF & 9 arms | `A/B/C/D/D_asym/E/F/G/H` + `biascal` + controls | COMPLETE | `src_adv`: `-0.270 → +0.355` (eval `+0.328`) |
| 4–6. Eval & contrasts | 7 regs, raw+EMA, 10k boot, interactions | COMPLETE | `C−A=+0.0372`, `D−D_asym=+0.0490`, **`D=0.6651` leads all 6 nz regs** |
| 7–8. Verify & closeout | Zero-import verify, ckpts, report, push | COMPLETE | `all_passed=true`, `7/7` muts, `93 MiB` priv, `1.2 MiB` pub |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-S2D0-R (COMPLETE_VERIFIED; preserved; superseded by PB-S2D0-R2)
**Stage:** PB-S2D0-R source training consistency repair, S2C1-R CUDA parity & failure diagnosis (WEAR `sbj_1..17`, `20` configs, `7` regimes, zero `sbj_0`/sealed/IMU retraining).
**Status:** **COMPLETE_VERIFIED** (S2C1-R CUDA `pI=6.99e-6, sF=1.19e-7, sel_mm=0`; S2D0-R `all_passed=true, f1=0.0, boot=0.0, 6/6` muts); freeze `0110910...`, fix `5f6363f`; `0.3750/15.0` GPU-h incl. failed.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. S2C1-R CUDA parity | Matched device, `1e-4` tol, `20`-cfg sel | COMPLETE | `all_passed=true`, `pI=6.99e-6`, `sF=1.19e-7`, `sel_mm=0` |
| 2–4. Diagnose & repair | `R0/R1/R1m/R2/R3`, `unif`/`iid`, `biascal`, refs | COMPLETE | In-sample IMU `0.963/0.250` vs eval `0.621/1.130`; `R1_biascal=0.6412` |
| 5–6. Verify & closeout | Zero-import verify, report, trackers, push | COMPLETE | `all_passed=true`, `6/6` muts, `68 MiB` priv, `1.2 MiB` pub |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-S2C1-R + PB-S2D0 (COMPLETE_VERIFIED; preserved; audited by PB-S2D0-R)
**Stage:** PB-S2C1-R verification repair + PB-S2D0 temporal evidence valuation feasibility (WEAR `sbj_1..17`, `20` configs, `7` regimes, zero `sbj_0`/sealed/backbone retraining).
**Status:** **COMPLETE_VERIFIED** (S2C1-R `1,149` replays `<=5.67e-09`, `boot=0.0`, `8/8` muts; S2D0 `all_passed: true`, `max_f1_err=0.0`, `boot=0.0`, `7/7` muts); S2D0 freeze `e5bc279c...`, fix `69f718a`; `15602773_0/1` `0:0` (`0.2869/12.0` GPU-h incl. failed).
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. PB-S2C1-R | Errata, full replay, sel, labels, temporal boot, real muts | COMPLETE | `max_err=5.67e-09`, `boot=0.0`, `0` lbl/sel/const err, `8/8` muts |
| 2. PB-S2D0 decomp & audit | `d=1..8` utility strata, arrival/discarded audit | COMPLETE | `R²(sF,Δ1)<0.01`, `61.6%` iid disc (`alone +0.29`, `cond -0.025`) |
| 3. PB-S2D0 learnability | `A..H` (3-fold OOF), `I`, 5 S2B1 refs, 7 regs, EMA, 10k boot | COMPLETE | `F−G=+0.0095`, `H AUC=0.715`, `F−S2B1_F=-0.0439` |
| 4. Verify & closeout | Zero-import verify, reports, trackers, push | COMPLETE | `184 MiB` priv, `1.3 MiB` pub combined |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-S2C1 (COMPLETE_VERIFIED; preserved; audited by PB-S2C1-R)
**Stage:** PB-S2C1 Survival-Conditioned Persistent Memory (WEAR `sbj_1..17`, `20` configs, `7` regimes, zero `sbj_0`/sealed/backbone retraining; `J` `L=[16,32,64]` omitted: unsupported `d>8`).
**Status:** **PB_S2C1_COMPLETE_VERIFIED** (**S2B2 parity `0.00e+00`, verifier `all_passed: true`, `510` replays, `8/8` real mutations rejected**); freeze `32e90162...`; `15599423_0/1` `0:0` (`0.4856/8.0` GPU-h, `0.4776/40.0` core-h).
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1–4. Protocol, controls & selection | `A/A_eff/B/C/D/E/F/G` + diags `H/I`, 3 ops, `J` omitted | COMPLETE | `sel_early_constrained` feas: `G=3/20`, `B=0/20`, `A/C=20/20` |
| 5. Evaluation & diagnostics | Primary `F`/`fixed4`, 7 regs, 10k boot, mem diags | COMPLETE | `I_oracle=0.7224/0.353/0.252`; `G` loses to `B` (`sel_f1`) & `A` (`sel_seg50`) |
| 6. Zero-import verify | `510` replays, identities, `8/8` real muts | COMPLETE | `all_passed: true`, `8/8` rejected |
| 7. Closeout | Report, accounting, governance, push | COMPLETE | `168 MiB` priv, `4.4 MiB` pub |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-S2B2 (COMPLETE_VERIFIED; preserved; superseded by PB-S2C1)
**Stage:** PB-S2B2 Event-Conditioned Predictive Memory (ECEP-v2) full-cohort evaluation (WEAR `sbj_1..17`, `20` configs, `7` regimes, zero `sbj_0`/sealed/backbone retraining).
**Status:** **PB_S2B2_COMPLETE_VERIFIED** (**S2B1 parity `0.00e+00`, verifier `all_passed: true`, `510` replays, `7/7` real mutations rejected**); freeze `4e8edd82...`; `15599092_0/1` `0:0` (`0.3744/8.0` GPU-h, `0.3639/40.0` core-h).
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1–2. Setup & event signals | `20/20` parity, deployable `sH/sJ/sF` all 19 classes | COMPLETE | `sF AUC=0.648–0.768` > `sH=0.613–0.727` > `sJ=0.559–0.605` |
| 3–5. Memory, selection & eval | `A..I` + oracle `J`, `H`/`F` inputs, 3 ops, 7 regs, 10k boot | COMPLETE | `G=0.7181/Early=0.255`, `H=0.7175/0.256`; `H−F Early=+0.0402` |
| 6. Zero-import verify | Real ckpts/features/`.npz`, `510` replays, `7` real muts | COMPLETE | `all_passed: true`, `7/7` rejected |
| 7. Closeout | Report, accounting, governance, push | COMPLETE | `253 MiB` priv, `5.7 MiB` pub |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-S2B1-R (COMPLETE_VERIFIED; preserved; superseded by PB-S2B2)
**Stage:** PB-S2B1-R ECEP temporal utility, relationship diagnostics & fragmentation audit (WEAR `sbj_1..17`, `20` configs, zero `sbj_0`/sealed).
**Status:** **PB_S2B1R_COMPLETE_VERIFIED** (**S2B1 repro `0.00e+00`, verifier `all_passed: true` + `6/6` real mutations rejected**); freeze `070d9746...`; `15597252_0/1` `0:0` (`0.310/4.0` GPU-h).
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1–4. Replay, diags, EMA | `20/20` repro, `H/J/G` rel diags, joint `(γ,b)` EMA, Pareto | COMPLETE | `H AUC=0.77–0.81` vs `J=0.62–0.64`; `F_emasel_f1=0.7160` |
| 5. Zero-import verify | Real `.npz` arrays + `6` real mutated copies | COMPLETE | `all_passed: true`, `6/6` rejected |
| 6. Closeout | Report, accounting, push | COMPLETE | `259 MiB` priv, `2.8 MiB` pub |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-S2B1 (COMPLETE_VERIFIED; preserved; superseded by PB-S2B1-R)
**Stage:** PB-S2B1 Event-Conditioned Evidence Propagation (ECEP) full-cohort evaluation (WEAR `sbj_1..17`, `20` configs, zero `sbj_0`/sealed).
**Status:** **PB_S2B1_COMPLETE_VERIFIED** (**`all_passed: true`, `510/510` replays `<=9.53e-7`, `7/7` mutations rejected**); freeze `8bd62b62...`; `15596993_0/1` & `15597095` `0:0` (`0.180/20.0` GPU-h).
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1–5. Train, controls & eval | `f_src`, temp cal, `A–J`, `bgcal`, 7 regimes, `10k` boot | COMPLETE | `H_raw=0.6622` vs `G=0.6618`, `J=0.6620` (n.s.); `C_bgcal=0.7043` |
| 6. Zero-import verify | Direct prod `.npz` replay (`A–J`), `7` real muts | COMPLETE | `<=9.53e-7`, `d0=8.88e-16`, `leak=0.0`, `7/7` rejected |
| 7. Closeout | Report, accounting, push | COMPLETE | `266 MiB` priv, `1.6 MiB` pub |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-S1C (COMPLETE_VERIFIED; preserved; superseded by PB-S2B1)
**Stage:** PB-S1C activity status (`q`) vs semantic identity (`r`) under delay (WEAR `sbj_1..17`, zero training, zero `sbj_0`/sealed).
**Status:** **PB_S1C_COMPLETE_VERIFIED** (**`all_passed: true`, S1B repro `0.0`, `204/204` replays, `7/7` mutations rejected**); freeze `55027a5f...`; `15596311` `0:0` (`0.860/5.0` GPU-h incl. failed).
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1–3. Replay & factorize | `MM/MM`, `IMU/IMU`, `IMU/MM`, `MM/IMU`, mixes, `bgoff`, EMA, decomp | COMPLETE | `max_rec=7.77e-16`; **`mix_w0.5=0.6818` beats all 7 regs** |
| 4. Common validator | Zero-import, `204` real replays, `7` real mutated copies | COMPLETE | `7/7` rejected; S1B repro `0.0` exact |
| 5. Deliver & closeout | Report, accounting, push | COMPLETE | `576 KiB` priv, `5.9 MiB` pub |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-S1B (COMPLETE_VERIFIED; preserved; superseded by PB-S1C)
**Stage:** PB-S1B stale visual interference & transition headroom (WEAR `sbj_1..17`, zero retraining, zero `sbj_0`/sealed).
**Status:** **PB_S1B_COMPLETE_VERIFIED** (**S1A audit `5/5` muts, `255` replays `0.0`; verifier `7/7` + `6/6` muts**); freeze `edcdbcc1...`; `15593069` `0:0` (`0.631/8.0` GPU-h incl. failed/cancelled).
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. S1A repair | `140/140` sched/split, `255` replays, `10k` boot, `5` muts | COMPLETE | `0` mismatch, `max_f1_err=0.0`, `5/5` muts |
| 2–4. Eval & headroom | `N/Z/M/S`, transitions, seg F1/edit, mixes, EMA, oracle | COMPLETE | `fix4 A_N pc03=0.2103 → A_Z=0.4158`; **`mix w0.5=0.6818`** |
| 5. Verify & closeout | Zero-import verifier, report, push | COMPLETE | `7/7 PASSED`, `6/6` muts, `516 KiB` priv, `1.8 MiB` pub |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-S1A (COMPLETE_VERIFIED; preserved; superseded by PB-S1B)
**Stage:** PB-S1A real-data asynchronous training degradation audit (WEAR `sbj_1..17`, `140` configs, zero `sbj_0`/sealed).
**Status:** **PB_S1A_COMPLETE_VERIFIED** (**`6/6 PASSED`**); freeze `8348ab6d...`; `15592397_0/1` `0:0` (`1.29/15.0` GPU-h).
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Historical audit | `M4/R6` parity, `sign_adjust` reversed CI erratum | COMPLETE | `578` JSON / `36` md reversed CIs documented; `A=R6, B=M4 (0.0)` |
| 2–4. Train & eval | `140` configs (`A–G × 4 rots × 5 seeds`), 7 regimes | COMPLETE | `B−A=-0.05832`, **`C−B=+0.04189` (`15/0/2`, beats B all 7 regs)** |
| 5. Verify & closeout | Zero-import verifier, report, push | COMPLETE | `6/6 PASSED` (`fg_ep20=0.0, rev=0, leak=0.0`); `347 MiB` priv |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B5A-R1 (COMPLETE_VERIFIED; preserved; superseded by PB-S1A)
**Stage:** PB-B5A-R1 Candidate 2 failure identification & predictive motion-prior feasibility (CPU-only, zero U02/sealed/GPU; PB-B5A preserved).
**Status:** **PB_B5AR1_COMPLETE_VERIFIED** (**`6/6 PASSED`** + **`7/7` blind mutations rejected**); freeze `f0e48354...`; `15591895` & `15592032` `0:0`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Repair & audit | B5A repro, inner-only `F_anchor`, PCA grids, `1024 s666` | COMPLETE | `|Δ|<=3.64e-7`; `pca_hist=0.28984`; `s666` = `α 1k→10k` jump |
| 2. Fixed headroom | Full `α×τ` surfaces, train/fixed-`τ`/oracle | COMPLETE | `full` oracle picks `τ=0.0, α=10k` (`0.28821`) |
| 3. Predictive priors | Nested OOF `S_pred/S_pose/S_dynamic/S_error` | COMPLETE | `oof_r2_hist=+0.282`; all pick `τ=0.0` at `full` |
| 4. `1s` vs `3s` diag | Matched eval sessions & training counts | COMPLETE | `U0111 3s` within `-9.0%`; `within→cross` `+0.0165` |
| 5. Verify & boot | Stratified 30s boot, inner-resel verifier + 7 muts | COMPLETE | **`15592032`**: `6/6` (`3.72e-15`) + `7/7 exit=1`; `0.57/40` core-h |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B5A (COMPLETE_VERIFIED; preserved; superseded by PB-B5A-R1)
**Stage:** PB-B5A Candidate 2 cross-modal motion-prior transfer feasibility (CPU-only, zero U02/sealed/GPU; Candidate 1 `FEASIBILITY_SCREEN_FAILED`).
**Status:** **PB_B5A_COMPLETE_VERIFIED** (**`6/6 PASSED`** + **`6/6` blind mutations rejected**); freeze `48f892cc...`; `15586777` & `15586812` `0:0`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Motion audit | `S_src`, `S_src_wc`, `S_diag`, `S_arm`, `S_dis`, anchor desc | COMPLETE | `effR=4.56`, top-4 `85.8%`, `cos=0.925/0.952`, `dis=0.921` |
| 2–3. Structured `K(τ)` & budgets | `A–I`, `64/256/1024/full`, 5-seed loss-avg, inner CV | COMPLETE | `full D_src=A_dir=0.29425` (`τ=0`), `E_diag=0.29413`; `persist=0.29150` |
| 4. Stats & blind verify | Stratified 30s boot, 0-import verifier + 6 mutations | COMPLETE | **`15586812`**: `6/6` (`boot=0.0`) + `6/6 exit=1`; `0.21/40` core-h |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B4A-R1 (COMPLETE_VERIFIED; preserved; Candidate 1 FEASIBILITY_SCREEN_FAILED; superseded by PB-B5A)
**Stage:** PB-B4A-R1 Candidate 1 failure identification (CPU-only, hash-verified B4A manifests, `U0109/U0111` anchors only; PB-B4A preserved).
**Status:** **PB_B4AR1_COMPLETE_VERIFIED** (**`8/8 PASSED`** + **`8/8` blind mutations rejected**); freeze `8e842946...`; speedup `5f213b6`; `15586539` & `15586626` `0:0`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Audit & synthetic | `16/16 k=1`, `c=1/10` CC, 5-seed synthetic test | COMPLETE | `1.14803` / `0.16952` / `0.16870`; `V0->V3 R²=+0.356/+0.482` |
| 2. Factorial `S0..S3` | 6 pairs × 4 controls, exact penalized RRR, `X->V` diag | COMPLETE | `X0/V3 S3=0.29365` vs `pca_tuned=0.28984`; `rrr_svd=2.64e-16` |
| 3. Structured Ridge | `r∈{0.1..10}`, `r=1` parity, normal eqs, subsp ctrls | COMPLETE | `sym=0.0, r1=0.0, neq=3.89e-16`; `struct=0.29581` vs `dir=0.29425` |
| 4. Stats & blind verify | Loss-avg, stratified 30s boot, 0-import verifier + 8 muts | COMPLETE | **`15586626`**: `8/8` (`boot=0.0`) + `8/8 exit=1`; `0.85/40` core-h |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B4A (COMPLETE_VERIFIED; preserved; superseded by PB-B4A-R1)
**Stage:** PB-B4A shared predictive subspace feasibility (CPU-only, no U02, no sealed, no GPU; PB-B3C-R2 preserved).
**Status:** **PB_B4A_COMPLETE_VERIFIED** (**`8/8 PASSED`** + **`7/7` blind artifact corruptions rejected**); freeze `df1dde72...`; fix `394f3e0`; `15584199` & `15585146` `0:0`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Unimodal reps | `X0/X1` (`U0106` IMU-only `3,434`), `V0/V1/V2/V3` (src LOWO `9,889`) | COMPLETE | `X1 R²=+0.2184`; `V2 wR²=+0.2738`; `V3 ΔwR²=+0.1186` |
| 2. Cross-worker CCA/Ridge | 2 outer anchor folds (`U0109↔U0111`), LOSO inner CV, 8 pairs | COMPLETE | `X0/V3` `2A R²=-0.0768`, `te_cc=+0.199/+0.306`; `X0/V1 R²=+0.0090` |
| 3. Pairing specificity | `correct`, `rand_wrong` (5s), `pose_wrong`, `circ_shift >=30s` | COMPLETE | `100%` feas (`3684/3629`); `X0/V3` `correct < pose_wrong` |
| 4. Stats & blind verify | 30s block boot (`741` blks), 0-import verifier + 7 corruptions | COMPLETE | **`15585146`**: `8/8` (`8.88e-16`) + `7/7 exit=1`; `3.17/40` core-h |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B3C-R2 (COMPLETE_VERIFIED; preserved; superseded by PB-B4A)
**Stage:** PB-B3C-R2 verification repair & paired teacher-value identification (PB-B3C-R1 preserved).
**Status:** **PB_B3CR2_COMPLETE_VERIFIED** (**`9/9 PASSED`** + **`8/8` blind artifact corruptions rejected**); freeze `434c138c...`; CPU `15579830` & GPU `15579831` `0:0`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. R1 errata & manifests | Document 5 R1 defects; persist fold/row/norm/hash manifests | COMPLETE | `CMJ_PBB3CR2_R1_ERRATA.json`; `task4_fold_manifest.json` |
| 2–3. Linear & decomp | `raw`/`aa` HC160, 1-to-1 `linear_sum_assignment`, exact `A,B`, pooled boot | COMPLETE | `7313/7313`, `0` dup/`0` ov; `q_err=9.06e-17`; `A_corr=0.13257` |
| 4. Fold-isolated GPU | `C/D/E × 3` controls × 5 seeds, `edf=10` alpha inversion | COMPLETE | ALL `9/9` `α=100k`; `E_corr edf10=0.1349, nat=0.1502` |
| 5. Blind verify & push | Zero-import blind verifier + 8 real corruptions, report, push | COMPLETE | **`15579978_0..8`**: `9/9` + `8/8 exit=1`; `0.277/20` GPU-h |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B3C-R1 (COMPLETE_VERIFIED; preserved; superseded by PB-B3C-R2)
**Stage:** PB-B3C-R1 correctness repair & cross-modal transfer mechanism identification (PB-B3C preserved).
**Status:** **PB_B3CR1_COMPLETE_VERIFIED** (**`7/7 PASSED`** + **`6/6` corruptions rejected**); freeze `097bb456...`; CPU `15577920` & GPU `15577921` `0:0`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Repair B3C correctness | `float64` weighted-Gram (`<=1e-10`), anchor LOWO vs session-CV, 5 nested orders | COMPLETE | `max_syn=1.55e-14/real=6.66e-16`; LOWO `α=10k` (`0.1330`); monotonic `5/5` |
| 2. Linear teacher transfer | `mix∈{0..1}`, true derangement, nonoverlap pose-neg, anchor acc | COMPLETE | LOWO picks `mix=0.25` (`0.13298 vs 0.13304`); `0` fallback/`0` overlap |
| 3. Reversal mechanism | Replay `C/D/E/F × 3` controls × 3 seeds, `α`/L2/spectrum, `1024` step ctrl | COMPLETE | `C/E α=100/1k` vs `gwrong 10k–1M`; `D_corr=0.1368`; `E_nat - gwrong=-0.0290` |
| 4. Physical diagnostics | ATR units, anti-aliased/rot-rel/mag-energy, diag targets | COMPLETE | `aa_hc_160` best (`3s=0.1326, 1s=0.0723`); `dmag +7.3%`, `wrel +6.6%` |
| 5. Verify & closeout | Zero-import same-seed verify (`<=1e-4`), 6 corruptions, push | COMPLETE | **`15578019_0..6`**: `7/7` (`4.86e-6`) + `6/6 exit=1`; `0.281/20` GPU-h |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B3C (COMPLETE_VERIFIED; preserved; superseded by PB-B3C-R1)
**Stage:** PB-B3C first cross-modal predictive transfer pilot (`U0101/0102/0104` frozen teachers, `U0106` IMU SSL, `U0109/0111` anchors, `U0206/0208/0209` eval only).
**Status:** **PB_B3C_COMPLETE_VERIFIED** (**`7/7 PASSED`** + **`5/5` corruptions rejected**, `10/10` coverage); freeze `3cd018fc...`; GPU `15576509` `0:0`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. R2 corrections | Weighted-Gram Ridge, common-cutoff `3s` vs `6s`, pose-neg audit | COMPLETE | `15576491` `0:0`; diff `1.65e-7`; `3s=0.0995→6s=0.0936`; reuse `6277/9841` |
| 2. Sync & roles | 4 ATR vs kpt audit, disjointness, post-cutoff mut, zero labels | COMPLETE | `ssl=3439`, `anc=7313/0`, `eval=8469/0`; mut `imu=0.0/vis=6.113` |
| 3–4. Pilot & eval | `64/256/1024/full`, `A–G`, 3 seeds, `50×` temp, block boot | COMPLETE | `A_hc=0.1355`; `E-C=-0.0577`; `E_nat=0.1525` < `gwrong/pneg/C`; `D=0.1410` |
| 5. Verify & closeout | Zero-import verify + 5 real corruptions, report, push | COMPLETE | **`15577073_0..5`**: `7/7` + `5/5 exit=1`; `1.089/20` GPU-h; `~2.95/40` core-h |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B3B-R2 (COMPLETE_VERIFIED; preserved; superseded by PB-B3C)
**Stage:** PB-B3B-R2 final bounded physical mechanism validation (PB-B3B & PB-B3B-R1 preserved).
**Status:** **PB_B3BR2_COMPLETE_VERIFIED** (**`8/8 PASSED`** + **`5/5` corruptions rejected**, `10/10` coverage); freeze `58f372c1...`; GPU `15576171` `0:0`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Repaired R1 verify | Replace line 73 hardcode; replay R1 ckpts + 5 real corruptions | COMPLETE | Clean `6/6` (EMA `0.0`, `E` nat `3.58e-7`); `15576177_0..4` `5/5` `exit=1` |
| 2–3. Targets & baselines | Masked disp, actual-dt speed, 9 LOWO baselines (static vs temporal) | COMPLETE | `zero=0.1460`, `lf=0.1183` (`72%`), `l3_ar=0.1101`, `fc=0.1077` |
| 4. Matched controls | 11 arms × 3 seeds (indep RNG), pose-matched neg, `within_op`/`6s` | COMPLETE | `E_disp` beats `spd_abl`; `pose_neg` recovers `effR 71.2/70.9` & `d3m` |
| 5. Temp & semantic | 100× temp (phys+sem), `regC`/`regB` `λ=0/0.5/1`, 12 subgroups, box boot | COMPLETE | `E rev=0.3417`; `G lfp sem=0.4258`; `regC λ=1 < F0 0.8503` |
| 6. Verify & closeout | Zero-import verify + 5 real corruptions, report, push | COMPLETE | **`15576443_0..5`**: `8/8` + `5/5 exit=1`; `0.615/12` GPU-h; `~1.05/30` core-h |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B3B-R1 (COMPLETE_VERIFIED; preserved; superseded by PB-B3B-R2)
**Stage:** PB-B3B-R1 corrected learned temporal prediction pilot (9 arms, 3 seeds, PB-B3B preserved).
**Status:** **PB_B3BR1_COMPLETE_VERIFIED** (**`8/8 PASSED`**, fail-closed zero-import); freeze `fbe070a4...` / fix `a1e4178`; GPU `15574620` `0:0`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1–2. Fixes & continuous SSL | Disjoint 100ms grid, 52-d mask, `C_succ`, `E` native, continuous SSL | COMPLETE | `18,497/0` disjoint; `cont_S1=9889/U02=8608`; raw mut `ctx=0.0/fut=5.0` |
| 3. Matched 9-arm pilot | `A–H` incl. pooled/token/wrong-pair JEPA, 3 seeds, 40 ep | COMPLETE | `G_jepa d1=0.0805/effR=74`; `E_nat d3=0.1232`; `H_wrong d1=0.1025/effR=38.6` |
| 4. Semantic & temp controls | `λ=0/0.5/1`, directed wrong gap, rev/blk/lfp/shuf | COMPLETE | `C_succ 0.4771 > C_cur 0.4554`; `λ=1 < F0 0.8503`; `0%` overcomes gap |
| 5. Verify & closeout | Fail-closed verifier, ckpts retained, errata, push | COMPLETE | **`8/8 PASSED`**; `0.32/12` GPU-h; CPU `~0.34/30` core-h; new priv `<20 MiB` |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B3B (COMPLETE_VERIFIED; preserved; superseded by PB-B3B-R1)
**Stage:** PB-B3B learned temporal predictive representation feasibility (`A–F` matched backbone, 3 seeds, PB-B3A-R1 preserved).
**Status:** **PB_B3B_COMPLETE_VERIFIED** (**`8/8 PASSED`**, fail-closed zero-import); freeze `597e7b2b...`; Slurm GPU `15574280` `0:0`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. R1 follow-ups | `regB` 100 train shuffles, directed corr, identical-`T` scaling | COMPLETE | `regB shuf p=0.604/1.000`; dev directed corr `-0.0122/-0.1161` |
| 2. Temporal feasibility | Causal 10 Hz body-rel seqs, fine-action audit, zero leak | COMPLETE | `29/29` act1hz; `cont_S1=8866 / cont_U02=6512`; leak `0.0` |
| 3–4. Pilot A–F & eval | `156K` Transformer, 3 seeds, 40 epochs, phys+sem+shuf | COMPLETE | `JEPA effR=73.6, lam0=0.4488 (+2.9pp shuf)`; phys `<persist/mean`; `λ=1 < F0` |
| 5. Verify & closeout | Fail-closed verifier, 5 verdicts, report, push | COMPLETE | **`8/8 PASSED`**; `0.113/12` GPU-h; **`NOT_READY_FOR_CROSS_MODAL_PILOT`** |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B3A-R1 (COMPLETE_VERIFIED; preserved; superseded by PB-B3B)
**Stage:** PB-B3A-R1 corrected mechanism identification & procedural-prior suppression audit (PB-B3A preserved).
**Status:** **PB_B3AR1_COMPLETE_VERIFIED** (**`9/9 PASSED`**, fail-closed zero-import); freeze `186ba181...`; Slurm `15573044` `0:0`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Verification & 64 arms | Complete-dataset mutation test + leaky ctrl; `591→567`; frac attr; `64` arms | COMPLETE | `0.0` × 3 wks; leaky diff `6.8783`; `24` = `box_start`; `64/64` KKT OK; `err=0.0` |
| 2. Operation `1000` audit | Inspect source/target `op 1000` & with/without sensitivities | COMPLETE | `S1 regC=0`; `only_op1000 (n=65)`: `gain=45.0, flips=65`; `without_op1000`: `0` flips |
| 3. Prior suppression | `λ∈{0,.25,.5,.75,1}`, `C∈{.001..100}`, retrained & frozen | COMPLETE | `λ=0`: `0.4210 vs 0.1398`; frozen `λ=1→0.5`: LL `1.5329→0.8988` (`-0.6341`) |
| 4–5. Shuffles & verify | `100` train shuffles; group info; fail-closed verifier + corruption tests | COMPLETE | `LL p=1.000, T1 p=0.069`; **`9/9 PASSED`**; CPU `~0.35/30.0` core-h, RSS `0.87 GiB` |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B3A (COMPLETE_VERIFIED; preserved; superseded by PB-B3A-R1)
**Stage:** PB-B3A physical predictive evidence identification (residual mechanism audit; PB-B2C preserved).
**Status:** **PB_B3A_COMPLETE_VERIFIED** (**`7/7 PASSED`**, zero prod imports); freeze `8c9089e0...`; Slurm `15572792` `0:0`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Nested fix & B2C errata | Fix outer-fold offset leak; mutation test; `700→700` & `B-excl` raw audits | COMPLETE | Mutation diff **`0.0`**; `16/16` `700→700` `null_sep`; `B-excl` `63.96%` prev-op |
| 2–3. 8-arm & shuffles | `regC/B × cur/cur_h1 × F0/F2`; `5×1000` inf & 5-seed train shuffles | COMPLETE | `48/48` KKT OK; `regC Top-1 p=1.0000`, `LL p=0.0060`; `regB LL p=0.2138` n.s. |
| 4. Attribution | Tie vs unique-max, worker/LOWO, support, scenario, `B-excl` | COMPLETE | **`50/50` gains on `prior_top_tie (n=67)` AND `U0209`**; `drop_U0209 +0/-1` |
| 5–6. Verdicts & verify | Zero-import verifier; 5 explicit verdicts; report, push | COMPLETE | **`7/7 PASSED`**; CPU `~0.11/20.0` core-h, RSS `0.87 GiB`, GPU `0` |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B2C (COMPLETE_VERIFIED; preserved; superseded by PB-B3A)
**Stage:** PB-B2C procedural support and boundary mechanisms (retrospective development on exposed workers; PB-B2B preserved).
**Status:** **PB_B2C_COMPLETE_VERIFIED** (**`9/9 PASSED`**, zero prod imports); freeze `f048b04a...`; Slurm `15572441` `0:0`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. B2B paired correction | Shared-perm + paired bootstrap (`B=2000`) for `F_k - F_0` | COMPLETE | Zero `F_k - F_0` `jmin` diffs survive Holm-3 (`ww .306–.489`, `xs .911–1.000`, `cw 1.000`) |
| 2. Boundary mechanism | `C ⊂ B`, `B-excl` (`374/567`), fixed-A check, `3×3` cross, masked ctrl | COMPLETE | Fixed-A 4-dec match; all 12 `B-excl` cells neg (`-.061..-.186`) → eval-pop effect |
| 3. Source exposure | Nested random thinning `0/1/2/4/8/full` × 20 seeds on `(700,700)` | COMPLETE | `d_p90 +0.3891→+0.9370`, `d_ll +0.0838→+0.1133`; common ctrl flat; class `700` present |
| 4–5. Priors & CM | Cross-fitted `visual_residual_F0/F2`; CM on `C` vs `B-excl` (`5×1000`) | COMPLETE | `vr_F0` best Top-1 (`0.8503/0.8486`), MRR, `regB` Brier (`0.2797`); `B-excl conj_p=.136–.879` |
| 6. Indep verify & closeout | Zero-import raw-data verifier; report, trackers, push | COMPLETE | **`9/9 PASSED`**; CPU `~0.28/30.0` core-h, RSS `0.87 GiB`, GPU `0` |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B2B (COMPLETE_VERIFIED; preserved; superseded by PB-B2C)
**Stage:** PB-B2B predictive capability and underestimation audit (retrospective development on exposed workers; R2 V3 preserved).
**Status:** **PB_B2B_COMPLETE_VERIFIED** (**`8/8 PASSED`**, zero prod imports); freeze `534c6388...`; Slurm `15570905` `0:0`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. R2 corrections & errata | Tie-expected ranking, strictly convex `L2(W,b)`, tie-aware Spearman | COMPLETE | `infl_top3=+0.1115..+0.1339`; `28/28` L2 `max_g<=1.58e-8`, `|sum(b)|<=7.4e-14`, `err<=5.55e-17` |
| 2. Synthetic identification | `3 paths × 5 conds × 500 reps` incl single-modality & complementary | COMPLETE | `jmin` FP `84–95%` single-mod; `conj` FPR `.048–.058`, pow `.920–.994` |
| 3–4. Ladder & controlled eval | `F0–F3`, natural & common (`n=1454`), worker pairs, LOWO, Holm-3 | COMPLETE | `F0` best ww/xs (`conj_p=.003/.021`); `F3` cw Holm `0.141` n.s.; `U0206_U0209` weak |
| 5–6. Source pred & verify | `regB/C` matched + fixed-A, zero-import verifier, report, push | COMPLETE | **`8/8 PASSED`** (exact LL parity); `regB F1/F2` improve calLL; CPU `~0.98/30.0` core-h |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B2A-R2 V3 (COMPLETE_VERIFIED; preserved; superseded by PB-B2B)
**Stage:** PB-B2A-R2 V3 full corrected qualification (retrospective development on exposed workers; V2 preserved).
**Status:** **PB_B2AR2_V3_COMPLETE_VERIFIED** (**`16/16 PASSED`**, zero prod imports); freeze `24aa4d12...` / V3.1 `d0c56ade...`; Slurm `15570479` `0:0`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Temporal fidelity | Pre-sort `op1hz/kpt2d/atr` audits; internal+endpoint gaps; full attrition | COMPLETE | `0` non-mono; `regC_h3 valid=3923`, `kpt_left_ep=2`, `kpt_int=6`; PoseWarper RF limit preserved |
| 2–3. Inference & CM specificity | `A/B/C × h=1/3/5 × 5 modes`, `5×1000` perms, symmetric 0.5/0.5 wb, `6×500` synthetics | COMPLETE | Null FPR `0.040–0.062`; nuis `jmin FPR=0.036`/pow `1.000`; `regC_h3 jmin +0.4165` vs cross-worker `+0.0522` n.s. |
| 4. Source prediction | Matched S1 + fixed-A sens, 6 arms, LOWO `C/α/T`, all-fold KKT `<=1e-6`, 2×3 decomp | COMPLETE | `20/20` L2 KKT `<=6.55e-8`, err `<=4.44e-16`; `regC_matched dev×unseen=96.2%`; `regB_matched hv calLL -0.1128` |
| 5. Indep verify & closeout | Zero-import raw-data verifier; preserve Attempts 1–2; report, trackers, push | COMPLETE | **`16/16 PASSED`**; flat zero-count bias ray documented; CPU `~0.95/20.0` core-h, RSS `0.85 GiB`, GPU `0` |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B2A-R1V (VERIFIED_WITH_EXPLICIT_EXTERNAL_LIMITATIONS; preserved; superseded by PB-B2A-R2 V3)
**Stage:** PB-B2A-R1V complete repairs & genuine raw-data independent verification before R2.
**Status:** **PB_B2AR1V_COMPLETE** (**`11/11 PASSED`**, zero prod imports; `VERIFIED_WITH_EXPLICIT_EXTERNAL_LIMITATIONS`); freeze `1b0e7cb7...`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1–2. Fidelity, solver & synthetic fixes | ATR/kpt ts audit; stable log-softmax vs hist; centered Simpson's | COMPLETE | ATR gap `30ms`, kpt `2602ms`; `max_pdiff=0.1433`, `fd=1.13e-11`, `simp=+0.7621` |
| 3–4. Exact enum, LOWO, 2×3 rare-edge | 720-perm enum; null cal; per-worker/LOWO Reg C; overconfidence | COMPLETE | `enum_p=0.1000`, `FPR=0.100`; all workers/LOWO positive (`cm p=0.001`); `dev×rare 72.3%` (`conf .906→.931`) |
| 5–6. Standalone verifier & R2 protocol | Zero-import raw-data verify; finalized R2 JSON | COMPLETE | **`11/11 PASSED`** (`raw_vis=raw_imu=0.0`); R2 ready (not executed); CPU `~0.04/10` core-h |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B2A-R1 (REPAIR_VERIFIED_WITH_EXTERNAL_LIMITATIONS; preserved; superseded by PB-B2A-R1V)
**Stage:** PB-B2A-R1 comprehensive implementation & methodological repair.
**Status:** **PB_B2AR1_COMPLETE** (`REPAIR_VERIFIED_WITH_EXTERNAL_LIMITATIONS`; `7/9` zero-import verify, 2 flags preserved; PB-B2A `PAUSE` & Direction A `ARCHIVED_PAUSED` preserved); freeze `59f9dfd4...`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1–2. Issue matrix & official source audit | 12 issues classified; `activity-class`/`wearables`/`vision` verified | COMPLETE | `7 RESOLVED`, `2 VERIFIED_CORRECT`, `2 EXTERNAL_PROVENANCE_UNAVAILABLE`, `1 UNRESOLVED` |
| 3–5. Regimes A/B/C, node-perm stats, KKT LL decomp | Synthetic tests + bounded real-data checks (`n_perm=1000`) | COMPLETE | `seen_rare=72.29%`; Regime C: `vis +0.1077`, `imu +0.1356`, `cm +0.5048` (`null +0.1855`, `p=0.001`) |
| 6–7. Zero-import verify & R2 proposal | Verify + draft `CMJ_PBB2AR2_PROPOSED_PROTOCOL.json` | COMPLETE | `7/9` (2 diagnostic flags preserved verbatim); R2 protocol ready (not executed); CPU `~0.03/15` core-h, GPU `0`, new priv `0 B` |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B2A (COMPLETE_VERIFIED; frozen rec: PAUSE; preserved; superseded by PB-B2A-R1)
**Stage:** PB-B2A procedural ambiguity & cross-modal predictive information qualification.
**Status:** **PB_B2A_COMPLETE_VERIFIED** (`9/9` indep checks PASSED, zero prod imports; frozen rec **`PAUSE`**, Simpson's paradox diagnosed post-hoc); freeze commit `af541ad9...`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. PB-B1 audit & causal windows | Exact parity; `8100/8200`; `END` excluded; 3s causal windows `h=1/3/5s` | COMPLETE | `5,006` within-box, `4,973` valid at `h=3s` (`0` missing kpt/ATR) |
| 2. Ambiguity & S1 edge support | Progressive contexts; distinct boxes; seen/rare/unseen | COMPLETE | `1,801` multi-worker trans (`SUPPORTED`); `322/451` (`71.4%`) U02 devs unseen in S1 |
| 3. Causal visual/IMU diagnostics | S1-only visual probes; U02 target-label-free similarity + cross-modal | COMPLETE | S1 probe `LL 1.1742->1.3126` (source failure); pooled `vis -0.1488 / imu -0.1177` (Simpson's); within-worker `+0.1467/+0.1441` per-ctx; `cm r=+0.4562` |
| 4. Decision classification | Frozen rule-based 5-axis verdict | COMPLETE | Frozen rec **`PAUSE`** (note exploratory within-worker signal) |
| 5. Indep verify & closeout | Zero prod imports; report; commit/push | COMPLETE | `9/9 PASSED`; CPU `~0.04/10` core-h, GPU `0`, new priv `0 B` |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B1 (COMPLETE_VERIFIED; preserved; superseded by PB-B2A)
**Stage:** PB-B1 OpenPack acquisition, integrity, role freeze & procedural opportunity qualification.
**Status:** **PB_B1_COMPLETE_VERIFIED** (`15/15` indep checks PASSED, zero prod imports; Direction A `ARCHIVED_PAUSED`); freeze commit `85b4a021...`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Official source correction | `sessions.md`/`subjects.md`/`8145223` (`104` sessions, `19` defects) | COMPLETE | `S1=54, S2=20, S3=20, S4=10`, `U0201=[S2,S3,S3,S4,S2]`, `19` defects verbatim |
| 2. Acquisition & integrity | 22 non-RGB ZIPs, MD5, safe per-user extract, 104-session audit | COMPLETE | `5.681/6.0 GiB`, `104/104` `op1hz/kpt2d/atr4` (`0` disc, `kpt3d 94/104`), 4 formerly ZIP-only verified |
| 3. Role freeze | Permanent alias grouping; sealed untouched; pushed before Task 4 | COMPLETE | `85b4a021...`, SHA `a4ace3b4...`, `U0206/0208/0209` marked exposed |
| 4. Procedural opportunity | Sequence/branching/LOWO/`S1->U02`/shuffle/causal horizons | COMPLETE | `5,006` within-box; `S1->U02` `cur_op=0.8881`, `h1=0.9115`, `elapsed=0.8127`; `99.3%` shuffle eligible |
| 5. Indep verify & closeout | Zero prod imports; accounting; report; commit/push | COMPLETE | `15/15 PASSED`; private `22.39/25 GiB`, CPU `~0.05/10` core-h, GPU `0` |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-B0 (COMPLETE_VERIFIED; preserved; superseded by PB-B1)
**Stage:** PB-B0 Direction A archival closeout & Direction B procedural-transfer feasibility.
**Status:** **PB_B0_COMPLETE_VERIFIED** (Direction A `ARCHIVED_PAUSED`, vanilla barycentric `PAUSED`; Direction B `FEASIBLE_WITH_DOCUMENTED_GAPS`); base HEAD `f4605c2f...`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Direction A archive & digest erratum | Preserve R1A–R2D-R2 + 3 unresolved 3m gaps; fix binary `_rows_digest` independently | COMPLETE | `68/68` seed-42 / `340/340` all-seeds exact (`0` mismatches, zero prod imports); `CMJ_PBB0_R2DR2_MANIFEST_DIGEST_ERRATUM.json` |
| 2. Direction B dataset audit | Official OpenPack (`0485a97`), MM-Fit (`e4b6b7e`), WEAR (`65cb6c4`) docs/metadata | COMPLETE | `16` distinct people (5 alias pairs); `84` sessions/`17` IDs in `zenodo.csv` (4 zip-only); `scenarios.md` 404 flagged; shortcut controls defined |
| 3. Reuse, blockers & MVP readiness | Inventory reusable infra vs retired assumptions; storage/compute estimates; MVP plan | COMPLETE | Non-RGB `5.13/13.53 GiB`; CPU `<0.01`/3 core-h, GPU `0`, downloads `0`, pub `<100 KB`/3 MB |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-R2D-R2 (COMPLETE_WITH_3_UNRESOLVED_PROJECTION_GAPS; preserved; Direction A archived)
**Stage:** PB-R2D-R2 final numerical and provenance correction, development cohort `sbj_1..17`, CPU-only.
**Status:** **PB_R2DR2_COMPLETE** (Item 1 `1,360/1,360 PASSED`; Item 2 **`65/68` strict gap**, `3` `3m` cells unresolved; Item 3 recomputed); protocol SHA `c506d62cdd549dd11d26d9d1ebcf8d9ba208e1cf567ff21e473caecfd1986277`, freeze commit `ba657154...`; base head `7837b9f0...`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. R2C 1,360-cert fix | Rebuild `all_pair` with `sampled_T` (`+171` trailing rows), zero prod imports | COMPLETE | `15565038` `0:0`; `0.02515 -> 2.43e-13`, `1,360/1,360` class match, `0` row mismatch (`manifest_digest_matches="0/68"` wrapper format note) |
| 2. 14 unresolved projections | Reuse `54` strict cells; refine only `14`; keep objective & tolerances unchanged | COMPLETE (3 unresolved) | `15565039_1..14` `0:0`; `65/68` strict (`34/34` `10m`), `68/68` feasible (`R~1e-15`), `3` `3m` unresolved (`rot=5 nat 1.70e-6`, `rot=6 nat 6.32e-6`, `rot=16 pca16 1.50e-6`) |
| 3. Recompute & contrasts | Recompute affected `BARY`/`BARY-MIX`, report full contrasts vs `P`/`P-HIST` | COMPLETE | `15565040` `0:0`; `10m` `BARY-MIX` trails `P`/`P-HIST` on disc (`nat AUPRC -0.0087`, `pca16 pwAUC -0.0097`); `3m nat` `NLLu +0.0820` vs `P-HIST`; CPU `2.43`/15 core-h, RSS `3.57`/32 GiB, priv `13.34 MiB`/2 GiB |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-R2D-R (COMPLETE_WITH_PRESERVED_FLAGS; preserved; superseded by PB-R2D-R2)
**Stage:** PB-R2D-R strict projection repair and competing regularization controls, development cohort `sbj_1..17`, CPU-only.
**Status:** **PB_R2DR_COMPLETE** (`9/11` independent checks passed; 2 flags preserved verbatim); protocol v1 SHA `f6aa2196fdce1f77a029b5c8bb8ed8841f13b4f73e18158519e8498e55112654`, freeze commit `ba9aee4`; base head `cab31a0a...`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Root-cause & strict repair | Audit 68 R2D projections; reuse strict-ok; end IPFP on col norm; adaptive `τ` to `2e-11` | COMPLETE | Historical: `19/68` strict (`38` gap, `32` `R_row`). Repaired: **`68/68` feasible** (`max_R=7.03e-11`, `0` invalid duals), **`54/68` strict gap** |
| 2. Corrected replay | Recompute `BARY`/`BARY-MIX`, diffs vs R2D | COMPLETE | `all_fits_converged=True` (`9.83e-9`); mean pred disagree `0.059%`/`0.035%`, max `|Δ19MF1| 0.00074` |
| 3. Competing controls | `BARY-MIX` vs `P`, `P-HIST` (`10m==P` exact), `P-STRONG`, `P-SMOOTH≡PAIRED-NULL-MIX`, `NULL-MIX`, `MIX` | COMPLETE | `10m P-HIST=P` `0.0`; `P-SMOOTH≡PAIRED-NULL-MIX` `0.0`; `BARY-MIX` beats all shrinkage/null controls (`+0.042/+0.072/+0.074` 19MF1 at `10m`), beats `MIX` cal (`−0.096`/`−1.076`), does not beat `P` on `10m` disc (`−0.002`) |
| 4. Independent verify | Zero prod imports; 1,360 R2C certs + 68 R2D-R projections + CIs | COMPLETE (2 flags) | `9/11` passed (`68/68` feasible/equiv `4.75e-15`, `CI=0.0`); flags preserved (`54/68` gap, `r2c_all_1360` `max_err=0.02515`); CPU `6.57`/40 core-h, RSS `2.52`/32 GiB, priv `75.4 MiB`/4 GiB |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-R2D (COMPLETE_WITH_STRICT_TOLERANCE_FLAGS; preserved; superseded by PB-R2D-R)
**Stage:** PB-R2D barycentric feasibility repair pilot (arXiv:1808.02681), development cohort `sbj_1..17`, CPU-only.
**Status:** **PB_R2D_COMPLETE** (`10/12` independent checks passed; 2 strict projection-tolerance flags preserved); protocol v7 SHA `6b3ed2286d71382f19960a014fbe8a3e49eec2f38c3111951b586fecf84b501c`, freeze commit `551543d`; pilot commit `2e0af4c`; base head `54273f58...`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Math & synthetic | Convex-order/martingale characterization; unregularized quadratic barycentric projection; SLSQP cross-check; soft-target equiv | COMPLETE | `all_passed=True` (`feas=3.44e-19`, `slsqp_diff=5.52e-9`, `equiv=2.22e-16`); v1–v7 chain preserved |
| 2. Pilot qualification | Full `rot0 native 10m` (`N=15,851`) before scoring; no subsetting | COMPLETE | `qualified=True` (`obj=0.067116`, `gap_fw=7.19e-7`, `ram=0.81 GiB`, `est68=4.38h`); slow HiGHS-loop `15563958` cancelled & documented |
| 3. Real-data comparison | 17 rots × 2 teachers × `3m`/`10m`, `λ=1/600`; `BARY`/`BARY-MIX`/`NULL-MIX` vs `P`/`SS`/`MIX` | COMPLETE | `17/17` jobs `0:0`, all fits converged (`9.91e-9`), `S_cos=0.977–0.997`; `3m` `BARY` NLLu `+0.33` vs `SS` `+6.64`; `BARY-MIX` beats `MIX` (`−1.08`/`−0.10`) & `NULL-MIX` (`+0.034`/`+0.074`), ties `P` on `10m` cal (`−0.003`), does not beat `P` on `10m` disc (`−0.002`) |
| 4. Independent audit | Zero prod imports; reconstruct R2C certs; verify projections/NLL/CIs | COMPLETE (2 flags) | `10/12` passed (`R2C=7.99e-15`, `NLLu=3.55e-15`, `CI=0.0`); `30/68` projections met strict `1e-6`/`1e-5` gap (`rot0 R_resid=7.23e-7`, flags preserved); CPU `4.04`/40 core-h, RSS `1.76`/32 GiB, priv `72.5 MiB`/4 GiB, pub `<0.4 MiB`/10 MB |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-R2C (COMPLETE — VERIFIED; preserved; superseded by PB-R2D)
**Stage:** PB-R2C moment incompatibility certificates and feasibility geometry (exploratory diagnostic), development cohort `sbj_1..17`, CPU-only.
**Status:** **PB_R2C_COMPLETE_VERIFIED**; protocol v2 SHA `0e680af4068061a74901d45bb21da03ed6194a619fbdc281e2c8057623f5f883`, freeze commit `b37d92e`; base head `67c78ae9...`; PB-R2B/R2A preserved.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Certificate derivation & synthetic | Derive `D`, gradient identity, `log(K)` & `LambertW((K-1)/e)` bounds (`~29.9094`), LP cross-checks, invariances | COMPLETE | `all_passed=True` (`K=2,3,5,19,50`, LP exact, perm/gauge `0.0`); attempt 1 preserved |
| 2. Existing R2B fit audit | Audit all 1,360 fits; witnesses (`P`/`SHUFFLE`/`SHRINK`); unclipped NLL; associations | COMPLETE | `0` witness failures/`0` contradictions/`max_id_err 4.62e-14`; `SS 53/136` (`34/34` at `3m`), `MIX 16/136`, `RANK 11/136`; floor diff max `15.50` (`18.85` p-level) |
| 3. Adaptive borrowing feasibility | Affine `α_ub` across 136 cells; synthetic LP; `rot0 native 10m` sparse LP pilot | COMPLETE | `3m` `α_ub` mean `0.466`/`0.607` (`34/34 < 1`); syn LP `0.9780` exact; `rot0` `α_ub=0.6229`, `N=300` `34.96s` exact, full `N=15,851` hit 600s limit |
| 4. Verification & closeout | Standalone verify (0 prod imports), accounting, report, tracker, commit/push | COMPLETE | `12/12 VERIFIED` (`D_indep diff 4.44e-15`), erratum preserved; CPU `0.293`/20 core-h, RSS `3.32`/32 GiB, priv `2.25 MiB`/3 GiB, pub `<0.2 MiB`/8 MB |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-R2B (COMPLETE — VERIFIED; preserved; superseded by PB-R2C)
**Stage:** PB-R2B unpaired information and cross-modal association feasibility, development cohort `sbj_1..17`, CPU-only.
**Status:** **PB_R2B_COMPLETE_VERIFIED**; protocol v2 SHA `555bb22fe1121da725d96657f51bef3f5949b8216cb02b3e0198784cfbb19732`, freeze commit `c4dadb9`; closeout commit `67c78ae9...`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Synthetic validation | Analytic grad/FD, convexity, `U=X`, `P` parity, gauge, shuffle, edge cases | COMPLETE | `all_core_passed=True`; `U=X` `0.0`, `P` obj `4.44e-16` |
| 2. Real-data feasibility | Compare `P`, `SS`, `MIX`, `SHRINK`, `RANK`, `SHUFFLE` (17 rots, 4 budgets, 2 teachers, `λ=1/600`) | COMPLETE | `1,360/1,360` converged; `SS` negative (`||W||_F` 21.89/51.60, NLL `+1.0754`, pwAUC `-0.0260`) |
| 3. Association reliability | Split-half `S`, block-perm null, within/between, BG vs FG orth, eff ranks | COMPLETE | `89.4–96.1%` within; H1–H2 beats null; `native` BG `22.6–30.3%` |
| 4. Readiness & verify | Doc-only 5-fold LOPO audit; standalone verify | COMPLETE | `17/17 VERIFIED`; CPU `0.502`/30 core-h, priv `17.47 MiB`/4 GiB |

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-R2A (COMPLETE — VERIFIED; preserved; superseded by PB-R2B)
**Stage:** PB-R2A foundational audit and sufficient-statistic feasibility, development cohort `sbj_1..17`, CPU-only.
**Status:** **PB_R2A_COMPLETE_VERIFIED**; protocol v6 SHA `3b6677bab798d0196b1aa644abece13f6653f738995695cf77ce3c35e0f7129e`, v6 commit `cccafd2`; initial freeze commit `9543657`; base head `04bcc040...`; historical outputs preserved.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Source/implementation audit | Trace official WEAR extraction timing/resampling/receptive field/stride/padding/rows/labels/pretrained provenance; audit roles/PCA/class weights/anchors/labels/temporal/repeated rotations/shuffles/aggregation; durations vs spans/blocks | COMPLETE | official pin `65cb6c4...` hashes verified; inertial 50Hz/50/50% overlap strict `<`/12×50=600; visual 60/30/60fps/2048-d feat_offset1; I3D extraction/receptive field/normalization UNVERIFIED; annotation quirks documented; roles 5/5/3/4; PCA pools unpaired only; balanced source weights 0.1093–2.3820; 85 manifests nested 6/20/60; durations 180/600/1800/mean9126.5s, anchor coverage 2.0/6.7/20/100%, full17 .35/1.16/3.48/17.65%; no material defect; task1 `32/32` VERIFIED |
| 2. Omitted R1E pairwise AUROC | 153 pairs; restrict {a,b}; positive a; tie-aware raw logit diff; both labels; average per participant/rotation; A/C/F invariance incl ties; coverage; E−A/E−F; shared 10k bootstrap; identities; metrics together; preserve historical CIs | COMPLETE | coverage mean 99.35% (88.89–100%), per-pair 64–68/68; A/C exact, F score constant shift/AUC diff0 incl synthetic ties; identities point/rep ~1.1e-16/0; primary pairwise E−A=E−F=E−C `+.00460 [+.00038,+.00874]`, F−A0; all-pair E−A pair AUROC `-.00977/-.00271/+.00146/-.00093`; 80 contrasts×12 metrics; 80 historical CI objects preserved; task2 `33/33` VERIFIED |
| 3. Regularization confound | Historical λ=1/n vs constant λ=1/600 with C=600/n; algebra/10m parity; refit A/E, reconstruct F; E−F/F−A both regimes, budget interactions, representation, convergence/trade-offs | COMPLETE | 10m n600 C=1 parity exact; 136 reused 10m fits (obj diff1.48e-12/metric0); 408 new fits max grad4.33e-9; 204 new+68 reused F max residual8.16e-13; primary identical E−F rMF1 -.0010, F−A +.0118; all-pair regime changes and 3m−30m native/PCA16 E−F budget interaction -.0052 [-.0099,-.0008]; task3 `32/32` VERIFIED |
| 4. Exact sufficient-statistic feasibility | Verify normalized objective/gradients/fitted optima/predictions/historical parity on synthetic/representative WEAR cells; target moment invariance; quantify teacher mu_q/S changes/effective rank/spectrum; independent-pool/assumption/support/distribution audit; no causal claim | COMPLETE | synthetic obj/grad diff4.4e-16/5e-17, W diff4.96e-15; invariance ~1e-17/W~1e-15; 4 existing cells obj/grad<=1.78e-15/hist<=1.82e-12/fresh W<=1.35e-14/pred exact; 272 rows max mu_q TV .4833, S rel Fro .4446/.8779, eff rank2.95/2.94, M identity8.05e-15; pool audit/no substitution; task4 `34/34` VERIFIED |

**Preserved failures:** Task1 audit attempt1 script checks; pairwise attempt1 job array over-strict F foreground-logit invariance; sufficient rot0 attempts1/2 swapped key; pre-reg parity local attempt1 synthetic row mismatch; verifier attempts stale audit receipt / missing BLOCK_ROWS, LABELS_ALL / fresh_newton bool-dict / canceled 15562903; logs/receipts preserved, protocol chain v1–v6 preserved, no scoring/tolerance/method changes. Resources CPU `~2.19`/20 core-h, GPU0, private `~58.1 MB`/3GiB, public `~6.6 MB`/12MB, downloads/installs0.
---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-R1E (COMPLETE — VERIFIED; preserved; superseded by PB-R2A)
**Stage:** PB-R1E full-class intercept control and external benchmark qualification (exploratory), development cohort `sbj_1..17`, CPU-only.
**Status:** **PB_R1E_COMPLETE_VERIFIED**; protocol v4 SHA `f767f6a6d6e947b6a7c54d6c6725afc2c6a33f095c79dd72c3655624a8ebce71`, freeze commit `c14a217`; scoring workers under preserved v3 SHA `90f2213...`; base head `8a3d360...`; historical PB-R1D/PB-R1C-R/PB-R1C/PB-R1B-R/PB-R1A preserved.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Intercept moment identity | Analytic unregularized-intercept identity; empirical all fit residuals; reconcile R1D C/D | COMPLETE | 544 fits max residual `1.185e-11`; C/D max target diff `4.35e-12`, delta diff `7.08e-11`, identity `4.66e-15`; stored parity `0.0`; task1 `29/29` VERIFIED |
| 2. Full-class control F | Frozen original W/b, solve 18 class offsets d[18]=0 on selected-anchor corrected targets; residual<=1e-10; no eval/labels; W unchanged; no foreground assumption | COMPLETE | 272/272 accepted, max residual `9.82e-13`, feature weights unchanged, F=A+d exact; R1D A/C/E parity `3,264` checks diff `0.0`; task2 `22/22` VERIFIED |
| 3. Feature-dependent transfer | E−F, F−C, F−A plus direct original-PCA16 comparison; 10k paired bootstrap; restricted/19-class/ranking/per-class; intercept vs feature-weight distinction | COMPLETE | 64 cells/64 contrasts ×29 metrics/1,152 per-class/64 transitions ×16; CSV 7,376 rows; primary 10m native/PCA16 E−F rMF1 `-.0010`, F−C/F−A `+.0118`; E−F restricted NLL `-.1100`; task3 `34/34` VERIFIED |
| 4. External benchmark qualification/closeout | OpenPack priority + MM-Fit docs/repos/caches; pinned commits; modalities/sync/annotation/background/participant-disjoint/splits/metrics/visual/license/storage/preprocess/compute; no acquisition; accounting/report/receipts | COMPLETE | Qualification JSON/CSV; source verification `83/83`; OpenPack 5.13 GiB zip/13.53 GiB extracted, 21 IDs→16 people; MM-Fit 39.11 GB video+1.74 GB zip, 10 participants; task4 `33/33` VERIFIED; CPU `~0.81`/10 core-h, private `~20.7 MB`/2GiB, public `~5.71 MB`/12MB; final receipt verified |

**Preserved failures:** worker attempt1 `15561797` (missing alias), worker attempt2 `15561804` (metric comparator list), aggregate attempt1 `15561844` (transition key sort), verifier stage3 attempt1 `15561969` (scoping), verifier stage4 attempts `15562011`/`15562076` (report key/final-receipt stale hash), canceled `15562075`; local source-verify attempt1 and verify3 debug attempt2; logs/receipts preserved, protocol chain v1-v4 preserved, no scoring/tolerance changes.
---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-R1D (COMPLETE — VERIFIED; preserved; superseded by PB-R1E)
**Stage:** PB-R1D teacher-side versus post-hoc adjustment mechanism identification (exploratory), development cohort `sbj_1..17`, CPU-only.
**Status:** **PB_R1D_COMPLETE_VERIFIED**; protocol v1 SHA `e8902adda11b1888457d0ffad4e1d3990427a4fc768f3b3e9d98fb29436079b3`, freeze commit `b7bacec`; base head `9ae02cd`; inherited PB-R1C-R/PB-R1C/PB-R1B-R/PB-R1A deterministic env/maps/manifests/metrics/bootstrap preserved; historical public/private outputs byte-preserved.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Instruction mapping/reconstruction | Map steps 1–5 to frozen protocol; reconstruct original/corrected logits and teacher deltas; verify historical parity; reuse existing fits | COMPLETE | protocol frozen before scoring; `1,088` original + `1,088` corrected predictions exact, metric diff `0.0`; teacher delta max diff `1.11e-16`/residual `8.60e-16`; task1 `22/22` VERIFIED |
| 2. Post-hoc controls A–E | Arms A unmodified, B teacher scalar delta on student BG logit, C/D offsets matching corrected-teacher/corrected-student anchor mean BG prob, E retrained corrected student; offset residual `<=1e-10`; B–D foreground invariance; no labels/eval fit leakage | COMPLETE | 48 offset metadata entries/rotation; max offset residual `1.50e-15`; B–D foreground max abs diff 0, pairwise diff 0, foreground-only argmax disagreements 0, restricted probs exact; task2 `23/23` VERIFIED |
| 3. Restricted/continuous metrics/transitions | Restricted foreground 18-class metrics/recall/ranking/transitions separately from continuous 19-class/BG/AUROC/AUPRC/coverage; all budgets/representations | COMPLETE | 80 cell keys; 64 transition groups; 64 contrasts ×29 metrics; `1,152` per-class recall contrast changes; CSV `8,080` rows/`1,796,759` B; results JSON `2,770,748` B; task3 `29/29` VERIFIED |
| 4. Paired bootstrap/final closeout | E−A/B/C/D paired 10,000-draw CIs, primary 10m native/PCA16 plus all-pair; independent reconstruction, accounting, report, commit/push/remote | COMPLETE | task4 `23/23` VERIFIED; primary restricted macro-F1 E−A/B/C/D `+.0108` all CIs >0; all-pair 19-class macro-F1 E−A `+.0369/+.0791/-.0500/-.0776`; CPU `~0.49`/10 core-h, private `~21.43 MB`/2GiB, public `~5.09 MB`/12MB; final receipt verified |

**Preserved failures:** aggregate attempt1 job `15561462` failed in CSV-only iteration after writing complete results JSON/private participant means; failure log preserved; reporting-only CSV writer produced CSV from frozen results JSON without changing estimates; all verification stages passed; no tolerance relaxation/scoring change after failure. No target-label tuning, outcome selection or date selection.
---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-R1C-R (COMPLETE — VERIFIED; preserved; superseded by PB-R1D)
**Stage:** PB-R1C-R background probability matching correction (exploratory), development cohort `sbj_1..17`, CPU-only.
**Status:** **PB_R1C_R_COMPLETE_VERIFIED**; protocol v1 SHA `efd038b65ae93ee0f899233880f0c94798f68e7cffb055e1c9da08a1918be41d`, freeze commit `3131ce1`; base head `33386c59...`; historical PB-R1C v6 outputs/private dependencies preserved byte-identical; erratum `CMJ_PBR1CR_BACKGROUND_MATCH_ERRATUM.json`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Spec audit/erratum | Confirm requested mean BG probability vs production raw-logit matching; preserve history | COMPLETE | Discrepancy confirmed 17×4; raw-logit mean prob error mean .1349/max .2677; erratum + historical PB-R1C 46 public/85 private + PB1BR 34 private/30 public preserved; task1 receipt `24/24` VERIFIED |
| 2. Corrected probability matching | Direction-wise scalar class-0 delta root solve; residual<=1e-10; foreground preserve; offset/identity/monotonicity checks; no labels | COMPLETE | Both directions all rotations/conditions; max residual `8.05e-16`, identity `0.0`, offset delta diff `1.78e-15`, monotonicity min step `.0171`, foreground diff 0; task2 receipt `24/24` VERIFIED |
| 3. Scoring/direct contrasts | 272 new fits, reuse original/historical cells, direct/equal-BG/interactions/gaps/per-class changes/CIs | COMPLETE | 272/272 strict `grad<=6.194331e-9`; reuse 272+272 exact parity; 48 student/24 teacher keys; 112 contrasts; 6,536 CSV rows; task3 receipt `25/25` VERIFIED |
| 4. Verification/closeout | Independent separate numerical reconstruction, replay fits, privacy/historical/resource accounting/report/commit/push/remote | COMPLETE | Independent matching delta diff `4.09e-14`; 272 KKT max `6.194336e-9`; 28 replays max W/b 0; task4 `21/21` VERIFIED; CPU `~0.97`/12 core-h, private `~41.97 MB`/2GiB, public `~3.94 MB`/12MB; final receipt verified |

**Preserved failures:** verify1 attempt1 job `15561065` NameError missing `N_ROTATIONS`; verify2 attempt1 job `15561085` verifier typo; local closeout attempt1 erratum-key script error; logs preserved, fixed verifier/closeout only, no scoring/protocol change. No tolerance relaxation; historical PB-R1C unchanged; no date/target-label tuning.
---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-R1C (COMPLETE — VERIFIED; stop after PB-R1C)
**Stage:** PB-R1C teacher transferability diagnostics (exploratory), development cohort `sbj_1..17`, CPU-only.
**Status:** **PB_R1C_COMPLETE_VERIFIED**; final protocol v6 SHA `193ba56cbab6746f82d71910979162f85881decb8a6aabe86e401cebbfcad577`, freeze commit `f48b3be0...`; base HEAD `e54318b9...`; v1–v5 protocols preserved; numerical erratum `CMJ_PBR1C_STAGE1_REFIT_ERRATUM.json`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Teacher audit/refit erratum | Audit training/weighting/scaling/probabilities/temperature calibration; diagnose stage1 refit parity; deterministic numerical env; rerun v6; audit/reuse rotation0 | COMPLETE | teacher audit PASSED 17 rotations ×4 reps; v6 deterministic Haswell OpenBLAS + NumPy X86_V3/AVX2; rot0 maps exact/KKT max `2.634e-9`, 144 fits reused; task1 receipt `26/26` VERIFIED |
| 2. Teacher representation grid | native/pca16_unscaled/pca16_standardized/pca32_standardized × native/PCA16 students × 3/10/30+all pairs paired+matched shuffled | COMPLETE | 17×144 new fits=2,448 all strict `grad<=9.843755e-9`; 96 reused cells/rotation=1,632 parity exact; task2 receipt `20/20` VERIFIED; all-pair macro-F1 `.1426/.1345`, `.1763/.1849`, `.1769/.1849`, `.1843/.1961` |
| 3. Teacher probability variants | native/PCA16 teachers × original/hard/source-crossfit-temp/bidirectional-bg-match × native/PCA16 students | COMPLETE | 48 new fits/rotation; task3 receipt `22/22` VERIFIED; 72 reference replays max W/b `0.0`; all-pair native bg `.1754/.1977`; pca16 bg `.0962/.0729` |
| 4. Aggregation/contrasts/report/closeout | Participant means/macro+FG F1/probability metrics/entropy/BG/interactions/residual teacher advantages; 10k paired bootstrap CIs; CSV/JSON/report/accounting/final receipt | COMPLETE | 112 student/40 teacher keys; 284 contrasts; CSV 9,268 rows/2,288,189 B; task4 receipt `29/29` VERIFIED; CPU `8.9469`/25 core-h, private `289,585,487` B/3GiB, public `~9.72 MB`/12MB; preserved failures 14; final `CMJ_PBR1C_FINAL_VERIFICATION_RECEIPT.json` |

**Preserved failures/errata:** teacher attempt1 `15550865` (inherited-map refit parity), teacher attempt2 `15550931` (rot4/5 max_iter1000), worker attempt1 `15551142` (manifest master precheck), teacher v3/v4/v5 superseded, stage1 v4 `15551190` failed 1/22 refit parity, verify1 v5 crash `15552131`, v5 stage1 `15552201` VERIFIED superseded, worker v5 `15552301` rot16 Newton failure/canceled others, diagnostics `15551992/15552014/15552035/15552073/15552076/15552077/15552085/15552336/15552343/15552351/15552370/15552374`, verify3 v6 attempt1 `15559726` reference-replay gtol mismatch (preserved; fixed to production 1e-8; rerun `15559825` VERIFIED 22/22). No tolerance relaxation, objective change or solver-limit change.
---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-R1B-R (COMPLETE — VERIFIED; stop after PB-R1B-R)
**Stage:** PB-R1B-R convergence correction + 2×2 video-teacher × IMU-student diagnostics (exploratory), development cohort `sbj_1..17`, CPU-only.
**Status:** **PB_R1B_R_COMPLETE_VERIFIED**; protocol v1 preserved SHA `30e2c4cf...`; scoring attempt1 failed before outputs (no tolerance change); protocol v2 SHA `35beab7f...`, freeze commit `fe90027`; base HEAD `756beee1...`; historical PB-R1B outputs byte-preserved.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Convergence erratum | Audit cross-rotation fit_id dedup; reconstruct `(rotation,fit_id)`; reconcile denominators incl new-fit groups; downstream impact; versioned erratum | COMPLETE | Corrected existing soft fits 221/rep (native 221/221 hit maxiter, PCA16 14/221 hits/207 success); new-fit categories total 3,434 match builder groups; report `422/425`, `28/425` scope reconciled; audit/erratum + task1 receipt 16/16 VERIFIED |
| 2. Freeze/additive solver | Freeze before scoring; retain objective/regularization; converged solver objective/gradient checks + independent reference; no silent iteration-limit acceptance | COMPLETE | v1 attempt1 failed preserved (no outputs); v2 protocol frozen `fe90027`; gauge-fixed orthogonal-eigenbasis block-preconditioned Newton; 1,632/1,632 fits converged max grad 9.778e-9; self-checks + task2 receipt 13/13 VERIFIED |
| 3. 2×2 runs | Native/PCA16 video teacher × native/PCA16 IMU student at uniform 3/10/30 min + all pairs T=1; matched shuffled controls; supervised references; reuse only with parity | COMPLETE | 17 rotations ×96 fits (16 paired+80 shuffled); 62 reused cells/60 unique fits per rotation parity exact; task3 receipt 15/15 VERIFIED; 24 independent reference replays passed |
| 4. Reporting/closeout | Participant-paired CIs for teacher/student/interaction/budget/supervised gaps; teacher quality/background/foreground/per-class/conditioning/solver diagnostics; optimization vs representation distinction; report/CSV/JSON/receipts; commit/push/remote | COMPLETE | 85 contrasts; optimization effect |Δ|<=0.0004; 10m uniform Tn/Sn .1065, Tn/Sp .1180, Tp/Sn .1258, Tp/Sp .1582; interaction +.0209; task4 receipt 19/19 VERIFIED; CPU 6.5464/25 core-h, private 117,808,201 B/3 GiB, public ~2.97 MB/12 MB; failures preserved |

---

# PROGRESS_TRACKER.md — ACM MM Paper B PB-R1B (COMPLETE — VERIFIED; stop after PB-R1B)
**Stage:** PB-R1B soft-distillation opportunity diagnostics (exploratory), development cohort `sbj_1..17`, CPU-only.
**Status:** **PB_R1B_COMPLETE_VERIFIED**; protocol SHA `c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13`, freeze commit `de2157e2c319c47372800fd3308d0d914334cf6c`; base HEAD `9468fd6407bc7b00e19fd177c5b5a11ac0d6bf7e`; historical PB-R1A/earlier evidence preserved.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Reconstruction/audit | Independently reconstruct existing soft paired/shuffled/allocation contrasts+CIs; audit teacher quality, background collapse, class coverage, convergence, conditioning | COMPLETE | Task1 v3 job `15548814` audit PASSED; v1/v2 failures preserved with erratum; reconstruction max diff `0.0`; native convergence 13/13 maxiter vs PCA16 1/13; native all-pair background .710 vs true .400; conditioning median 7.19e5 vs 4.89 |
| 2. Learning curves | 1/3/10/30 min+all x contiguous/random/uniform x native/PCA16 + matched shuffled controls every budget; reuse verified PB-R1A cells after parity | COMPLETE | Job `15548778` 17/17; 3,434 new fits total; 84 reused cells/fits parity exact; task2 receipt `13/13` VERIFIED; paired uniform 10m PCA16 .1582/30m .1839; matched gaps negative; shuffled low |
| 3. Sensitivity | 3/10m uniform PCA dims 8/16/32/64/128/native x T=1/2/4; descriptive only no label selection | COMPLETE | 612 sensitivity cells; task3 receipt `12/12` VERIFIED; 10m pca32 T1 .1599 vs pca16 T1 .1582; native T1>T2>T4 |
| 4. Selection comparison | Uniform vs IMU-only k-center/D-optimal 3/10m PCA16 T=1 equal k 10s blocks identical pools no unselected video/annotation access; retrospective coverage | COMPLETE | 4 new selection conditions; task4 receipt `14/14` VERIFIED; uniform 10m .1582 > kcenter .1398/dopt .1383; coverage higher for uniform |
| 5. Gaps/failures/compute | Matched supervised IMU gaps, participant CIs, foreground, failure patterns, coverage vs efficiency, compute, report/CSV/JSON | COMPLETE | Task5 receipt `23/23` VERIFIED; CSV 4607 rows; report/JSON/accounting/final receipt; CPU 1.8328/50 core-h; private 212,116,471 B/5 GiB; public ~5.44 MB/12 MB |
| 6. Closeout | Preserve failures, commit/push public-safe, verify remote HEAD | COMPLETE | Task1/aggregation errata preserved; independent verification stages 1-5 VERIFIED failures0; final receipt/accounting/governance under `acmmm/paper_b/pbr1b/` |

---

---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-R1A (COMPLETE — VERIFIED; stop after PB-R1A)
**Stage:** PB-R1A real-data recognition, few-pair transfer and temporal allocation feasibility (executor-only), development cohort `sbj_1..17`, CPU-only.
**Status:** **PB_R1A_COMPLETE_VERIFIED**; protocol v3 SHA `97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb`, freeze commit `d191deeab75e42b0c555873383ecd80a173cf793`; initial head `e05ed7f063e863925a80311a7071caa78947b4ff`; audit receipt SHA `f6981fe4012ac1528003ce063fc35e174d91b962462e0110a32c0f31cd3e0fac`; historical PB-P2A/earlier evidence preserved.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Audit/freeze | Audit cache/temporal support/boundary labels/feature provenance/official conventions; freeze protocol before scoring | COMPLETE | Audit passed job `15546657`; 34/34 feature hashes, 51,717 sampled rows/modality, 85 manifests master `f31ddfca...`; protocol v3 frozen commit `d191dee`; attempts/failures preserved |
| 2. Few-pair recognition | 17 disjoint rotations ×5 seeds, 5 labeled video /5 IMU-only/3 paired/4 eval; IMU deployment; native 600/2048 primary, PCA16 diagnostic; native boundary/preprocess/regularization frozen | COMPLETE | Final scoring array `15547652` 17/17; 238 cells/236 fits per rotation; native/PCA16; no target labels in transfer/tuning |
| 3. Temporal allocation | Nested 1/3/10/30 min + all anchors; equal per-anchor duration; contiguous/uniform/random 10s blocks; label-blind no unselected video access; post-hoc coverage/redundancy | COMPLETE | 85 frozen manifests; nested/equal duration verified; post-hoc duration/class/redundancy in `PB_R1A_RESULTS.json` |
| 4. CPU baselines/equivalence | Majority, privileged supervised IMU/video/fusion, matched-duration labeled IMU, LightAlign-style ridge, direct logit ridge, Procrustes, soft-label distillation, historical predictive alignment, shuffled controls | COMPLETE | All implemented; privileged separated; matched-alpha ridge/logit equivalence 34/34 pass max diff `6.04e-14`; GCV label-free regularization sensitivity recorded |
| 5. Metrics/gates/bootstrap | Participant-averaged macro-F1 primary; balanced accuracy, foreground macro-F1, per-class, negative transfer; 10,000 paired participant bootstrap; gates G1–G4; uniform separately | COMPLETE | Gates all FAIL: G1 `.3140/.3567`; G2 `+0.42pp`; G3 `-5.53pp`; G4 `-0.24pp`; no threshold changes; JSON/CSV/report |
| 6. Independent verification | No production imports; verify access/sampling/preprocessing/prediction reconstruction/metrics/gates | COMPLETE | Job `15548162` VERIFIED 35/35 failures0; tolerances `atol=1e-8, rtol=1e-6`; discrete exact; all 17 rotations replayed; max errors 0 except GCV `4.42e-9` |
| 7. Closeout/resources | Governance/report/accounting/ledger/job manifest/final receipt/hashes/commit/push/remote | COMPLETE | CPU `26.2353`/50 core-h incl. 4 preserved failures, GPU0, private `266,635,579` B/5GiB, public ~4.18 MB/12MB; no downloads/installations; stop after PB-R1A |
**Preserved failures:** audit attempt1 `15546624`; pre-scoring run attempt1 `15546746` (17 failed); run attempt2 `15546847` (1 failed/16 cancelled, 0 outputs; binary sklearn logistic expansion fixed in protocol v3); aggregate attempt1 `15548158` (nested dict; fixed in versioned aggregate v2). Errata/protocol v1/v2/aggregate v1 preserved; no methodology/tolerance/threshold change.
---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-P2A (COMPLETE — VERIFIED; stop after PB-P2A)
**Stage:** PB-P2A WEAR real-data feasibility (executor-only), development cohort `sbj_1..17`, CPU-only.
**Status:** **PB_P2A_COMPLETE_VERIFIED**; protocol SHA `3ca38c29fdf10ba7ad9ea5657b1104e76f8672999517d4cd514e15453bf94de2`, freeze commit `8af54958786d211897c61ca19d166143b18a5370`, base `d9aa024aa96d93a16d4a7d11c5f8fb4c3b5e487a`; Gate0 SHA `9a7e5441088d4d330b19c56d06c239b099b74d6f202c2cbe4d664feb0a9229f8`; historical PB-P1B-R preserved with additive -14 B reconciliation.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Gate0/freeze | Verify authorized features/annotations/splits/selection; outcome-blind profile; freeze protocol before scoring | COMPLETE | Gate0 job `15544451` 128s; 34/34 features; 29,258/51,717 eligible; 85 anchors/680 candidates/174,080 queries/0 infeasible; protocol freeze commit `8af5495` remote verified |
| 2. Implement/run scoring | Preprocess unpaired only; 12 arms A-L+GS/SC, HP diagnostic, grids, exact retrieval; all rotations/seeds/m/directions | COMPLETE | Initial job `15544469`; corrected job `15544580` 17/17 after erratum; private rotation outputs under authorized `pbp2a/rotations/` |
| 3. Erratum/recovery | Detect/fix preprocess sentinel mask bug; preserve v1/failed verification; no tolerance relaxation/methodology change | COMPLETE | Verifier attempt1 `15544539` FAILED 11/12; v1 preserved; v2 SHA `e7dd1add...`; full rescoring job `15544580`; `CMJ_PBP2A_ERRATUM_V1.json`; failed receipt preserved |
| 4. Aggregate/CSV/report | Participant-first equal-participant aggregates, 10,000-draw paired bootstrap, all comparisons/budget/high-pair/grids/diagnostics/negative outcomes | COMPLETE | `PB_P2A_RESULTS.json`, `CMJ_PBP2A_COMPARISON_TABLE.csv` 3914 rows, `PB_P2A_REPORT.md`, `CMJ_PBP2A_SOURCE_MATRIX.md` |
| 5. Independent verification | No-production imports; hashes/data/selection/anchor isolation; replay every rotation; aggregate/bootstrap/CSV; coverage/timing/caps/privacy; historical reconciliation | COMPLETE | Final verifier job `15544614` VERIFIED 14/14 failures0; replay max W diff `1.45e-12`, metric diff 0 |
| 6. Closeout/accounting | Governance records, manifest/ledger/accounting, docs/state, final receipt, commit/push/remote; stop after PB-P2A | COMPLETE | CPU `1.2778`/30 core-h, GPU0, private `571,831,438` B/3GB, public ~`2.6 MB`/12MB; historical PB-P1B-R preserved; final closeout docs/receipt |
---
---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-P1B-R (COMPLETE — VERIFIED; stop after PB-P1B-R)
**Stage:** PB-P1B-R targeted correction (SOBI arm L; condition10 finite-T population) and final closeout.
**Status:** **PB_P1B_R_COMPLETE_VERIFIED**; contract SHA `8f371e1211c084d370ed146cb864f2395f2ae3867577358995df2c319aed4d3b` frozen commit `994041e`; pre-correction head `74be079`; protocol SHA `dc8dd664...`; original artifacts and 1000 frozen systems unchanged.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Freeze contract | Pin originals/hashes; enumerate affected/unchanged fields; preserve originals; commit/push freeze/remote | COMPLETE | Contract freeze commit `994041e0...` remote verified; 25 public/private hashes + 1000-system manifest digest pinned |
| 2. SOBI L correction | Correct L all 2600 cells; whitened signs; preserve assignment/Jacobi/diagnostics; parity; runtime separately | COMPLETE | Job `15543179` 10/10 tasks; 1000 corrected systems; assignments match, sweeps diff0; runtime receipt |
| 3. Condition10 population correction | Gamma_perm; corrected standards/noise; J 200 cells; all-arm pop residuals/errors; corrected L overlap; H/G empirical preserved | COMPLETE | Correction worker + independent replay; J m4/m16 R@1 `0.1809`/`0.9255`; popres nonzero; 64 est keys/system |
| 4. Versioned outputs | Corrected JSON/CSV/report A-L/DSA/lambda/paired/bootstrap; unaffected exact parity; timing/metadata separate | COMPLETE | `PB_P1B_R_RESULTS.json`, `CMJ_PBP1B_R_COMPARISON_TABLE.csv`; 617900 unchanged private fields exact; 418 allowed public paths; 337160 unchanged CSV cells exact |
| 5. Independent verification | No-production-import corrected SOBI synthetic; condition10 identity; representative replay all condition/m; parity/inventory; aggregate/CSV/bootstrap; historical hashes; tolerances | COMPLETE | Job `15543227` VERIFIED 10/10 failure0; 10000-draw bootstrap reconstruct; 0 disallowed |
| 6. Final report/closeout | Corrected primary m grid, paired CIs, G vs DSA, effects/negative outcomes, J/L changes, convergence qualifications, costs/limitations; docs/state/manifest/ledger/accounting; commit/push/remote | COMPLETE | `PB_P1B_R_REPORT.md`; CPU `6.0675`/40, GPU0, private `115,897,536` B/4GB, public `~10.6 MB`/20MB; final receipt and remote verification |
---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-P1B IMPLEMENTATION AUDIT (COMPLETE — MATERIAL DEFECTS REPORTED; AWAITING DECISION)
**Stage:** PB-P1B Direct-Horizon Predictive Identification under Partial Observation — implementation audit and technical recovery only; frozen outputs preserved.
**Status:** **AUDIT_COMPLETE_MATERIAL_DEFECTS_REPORTED_AWAITING_DECISION**; protocol SHA `dc8dd664bb9066242fb10dcdbe235fb88f5858a2540894214297bfc615f47bdf`, freeze commit `d4e626d00dee95c37965a06e872206300bddc512`; pre-PB-P1B base `34a9aa381aa28b67f420b7ecff0ea5be15565664`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| 1. Job/attempt audit | Check 15539284; preserve failed jobs; count attempts | COMPLETE | 15539284 COMPLETED 37s; failed profile 15538646/aggregate 15539022,15539034/verifier 15539591,15539676 preserved with logs/sacct; retries 15538720/15539520/15539699 tracked |
| 2. Counts/nested consumers | 1000 systems, 2600 system-m, 31200 A-L, 2400 controls, 14400 restarts, 6000 lambda; reject missing/duplicates | COMPLETE | audit counts exact, zero defects; aggregator tag extraction bugs and DSA convergence-summary key-map bug fixed/reporting regenerated from frozen files; CSV byte-identical; checker/report consumers audited |
| 3. Condition10 population defect | Derive permutation covariance/noise/std; assess J/diagnostics/H; preserve frozen; versioned erratum/inventory | COMPLETE | `PB_P1B_ERRATUM_V1.md`/`pbp1b/CMJ_PBP1B_ERRATUM_V1.json`; formula check 2.66e-15; b_perm 0.01555–0.12667; J/diagnostic/H assessed; frozen outputs preserved; correction est 0.09 CPU-h |
| 4. SOBI/DSA/delay audit | Whitening/assignment/sign/inverse W formula; synthetic nonidentity test; DSA det±/selection/delay indexing | COMPLETE | SOBI synthetic frozen error 15.737 vs corrected 4.01e-9 (eval 1.49e-10); affects L all 2600 cells; cost est 1.1381 CPU-h; DSA 2400/14400 records all valid, delay indexing passed, grad rel 5.11e-10 |
| 5. Zero-norm/ties/NaN/rank/bootstrap | Full tie/zero/NaN/rank diagnostics; bootstrap RNG/independent reconstruction | COMPLETE | tiezero job 15539520 50/50 complete: 0 zero rows, 0 ties, 0 NaN, min norm 0.001739; saved rank rows 4700 singular/15.06%, spectral ties 0; frozen verifier 10000-draw reconstruction passed |
| 6. Independent verification + intermediate milestone | Independently verify findings float64; commit/push public-safe audit milestone; maintain docs/ledger/accounting | COMPLETE | implementation audit independent receipt VERIFIED 7/7; frozen verifier receipt VERIFIED 24/24 (attempts preserved); resources CPU 5.4842/40 core-h, GPU0, private ~71.4MB/4GB, public ~5.4MB/20MB; final closeout deferred pending defect decision |
| Material disposition | Report exact affected arms and minimal correction cost before further scoring | COMPLETE | Affected: L all conditions/m; condition-10 J + all-arm population residual/estimation artifacts; combined minimal correction ~1.2281 CPU-h; no corrected rescoring performed; stop before further scoring |
---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-P0–PB-P1 (COMPLETE — VERIFIED; stop after PB-P1)
**Stage:** PB-P0 mathematical qualification; PB-P1 controlled synthetic feasibility: Predictive Cross-Modal Alignment
**Status:** **COMPLETE_VERIFIED**; protocol SHA `2659684b5d568ce8502bcb1e3a974bdc1e3eb499f20a73406c96fcaa4ce069d3` frozen after base HEAD `f61d8203062960ef35239c5efe484d8760f19c46`, freeze commit `b4e5e42`; prior PB-ASY1R and all historical evidence preserved.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| PB-P0 math | Normal equations/vectorized solver/uniqueness/identifiability; numerical + finite-difference checks; ridge reduction; Platonic equivalence; Krylov recovery; counterexamples; equivalence notes | COMPLETE | `pbp0/CMJ_PBP0_RESULTS.json` all 4 checks pass; solver max `9.79e-09`, grad rel `5.77e-10`, Krylov `3.64e-15`; `PB_P0_MATHEMATICAL_REPORT.md`; source matrix |
| PB-P1 profile/grid | Freeze generator/RNG/standardization/solver; profile one system per condition; run 13 conditions×100 systems×8 arms+grids (26,400 fits) | COMPLETE | profile job `15536799` 126s projected 1.986/30 CPU-h; main array `15536814` 65 tasks 6,171s exit0; canonical Procrustes recompute `15537102` + local completion; `PB_P1_SYNTHETIC_RESULTS.json`, `CMJ_PBP1_COMPARISON_TABLE.csv` |
| Independent verification | No-production imports; P0 solver/grad/ridge/counterexamples/Krylov; generator covariance/orthogonality/split isolation; noiseless population vs finite sample; representative results every condition; public/CSV reconstruction | COMPLETE | `pbp0p1/CMJ_PBP0P1_INDEPENDENT_VERIFICATION_RECEIPT.json` job `15537738` VERIFIED 7/7 failure0; 14 reps/4,704 metric comparisons within tolerance; public/CSV max `0.0`; Procrustes non-uniqueness fixed/preserved without tolerance relaxation |
| Closeout/resources | Reports, source matrix, CSV, accounting, checklist/state/manifest/ledger/progress/decision, final receipt, memory/AGENTS updates, commit/push remote equality | COMPLETE | CPU-only GPU0; CPU core-h 2.652222/30; private 32,298,407 B/3GB; reference 15,177,411 B/100MB; public `<20MB`; stop after PB-P1 |
---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-ASY1R (COMPLETE — VERIFIED; stop after PB-ASY1R)
**Stage:** PB-ASY1R Correctability versus Predictive Capacity
**Status:** **COMPLETE_VERIFIED**; protocol SHA `b2a5753e2353d20d8421490645fdf20886c775667b4f9fbbe6e665588d8a2c6a` frozen before scoring at commit `20168d3`; base HEAD `1fb117fe773365cd1df9ad3007837528ac4c85db`; historical evidence preserved.
| Task | Captured work | Status | Evidence |
|---|---|---|---|
| Historical parity/precheck/profile | Recover M2–M5 parity; 9 synthetic tests; A6000 profile | COMPLETE | 80 old ckpts, 140 old eval configs, 2,380 metrics max `8.88e-16`; precheck 9/9; profile job 15534675 37s projected 3.9175 h <5 |
| Production train/eval/bench/aggregate | 120 new checkpoints R1–R6; 140 eval configs; 20 benchmark tasks incl bounded suffix replay; public results/CSV | COMPLETE | train 15534853 20 tasks 7481s; eval 15535616 302s; bench 15535694 1003s; `PB_ASY1R_RESULTS.json`, `CMJ_PBASY1R_COMPARISON_TABLE.csv` |
| Independent checker | No production imports; 1040 trajectories, 280 bounded replay, 3640 literal checks, gradients/corruption/benchmark/public reconstruction, 220 checkpoints | COMPLETE | final job 15536168 VERIFIED 13/13 failure0; failed attempt 15535808 preserved, checker-only fixes, no tolerance relaxation |
| Closeout/resources | Report, final receipt, accounting, governance, memory/AGENTS/progress, commit/push remote equality | COMPLETE | GPU 3.763611/5 h, max concurrent 2/2, CPU 15.104444/40 core-h, private 1,204,534,606 B/6 GB, downloads 0, reference source 0; stop after PB-ASY1R |
---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-ASY0–PB-ASY1 (COMPLETE — VERIFIED)
**Stage:** PB-ASY0 mathematical/synthetic verification; PB-ASY1 replay-free asynchronous multimodal WEAR feasibility
**Status:** **COMPLETE_VERIFIED**; protocol SHA `8260604a1549ca76a9104708468df55e5c46cfcebe11fc61dd51ce3b01f223a5` frozen before scoring; base HEAD `746c447d09f8c399f467fab255603631665c5117`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| Protocol/reference/ASY0 | Freeze protocol; inspect official references; verify recurrence equivalence/edges/gradients/corruption/runtime-memory | COMPLETE | Protocol commit `0374cdf`; source correspondence; PB-ASY0 results + independent receipt VERIFIED, zero violations |
| Prechecks/profile | Differentiable short-sequence equivalence, truncated chunk semantics; A6000 profile before full | COMPLETE | Precheck 5/5 PASSED grad ~1e-16; profile job 15533380 16s projected 1.42 GPU-h <10 |
| PB-ASY1 production | Train 100 checkpoints; evaluate 7 arms ×7 regimes; benchmark streaming/replay; aggregate public results/CSV | COMPLETE | Training 15533395 20 tasks 3679s; eval 15533882 20 tasks 322s (140 configs/4165 metric reconstructions); bench 15533883 20 tasks 610s; public results/CSV/report |
| Independent verification | No production imports; 140 representative trajectories; arrival ledgers/state corrections/counts/no-leakage/corruption; benchmark/aggregate metrics | COMPLETE | Final `CMJ_PBASY1_INDEPENDENT_VERIFICATION_RECEIPT.json` VERIFIED 12/12 failure_count 0; logits 0.0, m5-vs-m7 3.05e-5, corruption/bench/agg 0.0; failures preserved, no tolerance relaxation |
| Closeout/resources | Report/results/table/receipts/accounting/checklist/state/memory/AGENTS/progress/commit-push remote equality | COMPLETE | GPU 1.418333/10 h, max concurrent 2/2; CPU 5.723333/60 core-h; private 2,110,019,992/10 GB; downloads 0; ref 28,484 B; public <20 MB; stop after PB-ASY1 |
---
---
# PROGRESS_TRACKER.md — ACM MM Paper B PB-L1 (COMPLETE — VERIFIED)
**Stage:** PB-L1 Evidence Lifetime Feasibility (L1A matched counterfactual replay, L1B predictability/practical retention, L1C independent verification)
**Status:** **PB-L1 COMPLETE_VERIFIED**; protocol SHA `1d18eea1c7894af9e91994349147269b69055a116010211dc9dca104ac3eb901` frozen before scoring; base HEAD `d286488207781ac8354f17acdaf7fadfcdccd27e`.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| Protocol/implementation | Freeze protocol before scoring; implement replay/branches/Delta/features/policy arms/aggregation/independent checker | COMPLETE | Protocol frozen commit `1c90363`; unit tests pbl1 7/7, pbl1c core 3/3; A6000 profile job 15532665 elapsed 67s parity max_abs 0.0 |
| L1A/L1B production | 24 rotation/seed/K configs; policy-fit-only fit/disjoint eval; A6000 benchmark; public aggregation | COMPLETE | final same-node job 15532845; `PB_L1_RESULTS.json`, `pbl1a/CMJ_PBL1A_RESULTS.json`, `pbl1b/CMJ_PBL1B_RESULTS.json`, `CMJ_PBL1_COMPARISON_TABLE.csv`; primary K10 C ridge−always P+ Macro-F1 -0.000853 CI [-0.001466,-0.000120], 3/17 positive (negative primary) |
| L1C independent verification | No production imports; representative full trajectories + 32 sampled episodes per config; exact actions/counts; corruption invariance; float64 metric reconstruction | COMPLETE | `pbl1c/CMJ_PBL1C_INDEPENDENT_VERIFICATION_RECEIPT.json` VERIFIED 369/369, failure_count 0; all logits/Delta/features/actions/metrics errors 0.0; failure history preserved, no tolerance relaxation |
| Closeout/resources | Consolidated report, receipts, accounting, memory/AGENTS/progress, commit/push remote equality | COMPLETE | `PB_L1_CONSOLIDATED_FINAL_REPORT.md`, `CMJ_PBL1_FINAL_VERIFICATION_RECEIPT.json`, `CMJ_PBL1_RESOURCE_ACCOUNTING.json`, checklist/state/manifest/ledger; GPU 0.1097/4 h, CPU 4.0716/40 core-h, private 589,352,063 B/8 GB, downloads 0; stop after PB-L1C |
---
# PROGRESS_TRACKER.md — PB-N5A–PB-N5F CAMPAIGN COMPLETE `VERIFIED`


- **2026-12-22T07:28:53Z final:** stages PB-N5A (metadata 8/8, replay 12/12, 1,428 trajectories/1,008 blocks zero error), PB-N5B (parity 24/24, replay 7/7, tests 1/1), PB-N5C (replay 8/8, tests 3/3), PB-N5D (replay 5/5, tests 3/3, H=1 parity error 0.0), PB-N5E (replay 5/5), PB-N5F (replay 5/5, 1,468 comparisons) all COMPLETED/VERIFIED. Consolidated report, final verification receipt and resource accounting produced; GPU 3.0675 h, CPU upper bound 24.79 core-h, private 828,963,679 B, public 2.97 MB, max concurrent 2; stop after PB-N5F.

---

# PROGRESS_TRACKER.md — PB-N3B–PB-N5 CAMPAIGN COMPLETE `VERIFIED`

- **2026-12-22T04:47:16Z final:** stages PB-N3B, PB-N3C, PB-N3D, PB-N4, PB-N5 all complete/verified; unit counts 7/7, 8/8, 5/5, 5/5+3/3 schema, 3/3; replays 7/7, 7/7, 7/7, 10/10, 6/6; consolidated report and final receipts created; GPU 3.099 h, CPU conservative 5.501 core-h, transfer 2,191,308,252 B, campaign private 6782772792 B, public 7811285 B, temp 14157590 B.

---

# PROGRESS_TRACKER.md — Campaign (PB-N4 complete; PB-N5 running)

- **2026-12-22T04:00:13Z PB-N4:** complete `VERIFIED` after aggregate schema repair; replay 10/10; GPU 1.359 h; PB-N5 running.

---

# PROGRESS_TRACKER.md — Campaign (PB-N3D complete; PB-N4 in progress)

- **2026-12-22T02:23:42Z PB-N3D:** complete `VERIFIED`; baselines K2/3/5/10; tests 5/5, replay 7/7; GPU 0.376 h; receipt 13da86e7872bce308c1d2c7b93ecd458d49291ba04e1c4dd72f66214cb6dba8a.

---

# PROGRESS_TRACKER.md — Campaign (PB-N3C COMPLETE `VERIFIED`; PB-N3D in progress)

- **2026-12-22T02:05:29Z PB-N3C:** complete `VERIFIED`; 12 models trained/evaluated; tests 8/8, replay 7/7; GPU 0.143 h; receipt d056a6f4...; next PB-N3D.

---

# PROGRESS_TRACKER.md — Campaign PB-N3B..PB-N5 (PB-N3B COMPLETE `VERIFIED`)

- **2026-12-22T01:50:15Z PB-N3B:** complete `VERIFIED`; 30 new features acquired/verified (1,922,473,024 B), all 34 dev features verified, groups/rotations exact, current-row-only wrapper and midpoint labels tested 7/7, independent replay 7/7; receipt `ec62de4c...`. Next: PB-N3C in progress. Relevant PB-N3A/PB-N2/PB-N1 historical trackers below preserved.

---

# PROGRESS_TRACKER.md — ACM MM Paper B PB-N3A (COMPLETE — VERIFIED; STOP AFTER PB-N3A)

**Stage:** PB-N3A — WEAR Data and Temporal Acquisition Qualification (executor-only)
**Final classification:** **`VERIFIED`** (visual extraction-internal provenance sub-item `UNVERIFIED` flagged); start/expected verified HEAD `eb4a953301eec78e5f784af4cef72eded5625f99`; final closeout commit/push local=remote verified in completion response.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| Freeze | Freeze acquisition manifest + implementation spec before downloading feature payloads | COMPLETE | `CMJ_PBN3A_SPEC_FROZEN.json` SHA `d429e2e0...`; `CMJ_PBN3A_ACQUISITION_MANIFEST.json` SHA `7ee3de62...`; status `FROZEN_BEFORE_FEATURE_PAYLOAD_DOWNLOAD`; `.npy` payloads downloaded only afterward |
| Task 1 | Record official endpoints/license/access/sizes/splits/chronology/annotations/classes/background/feature variants/window timing/provenance/leakage/independent accessibility | COMPLETE (with flagged unresolved sub-item) | `CMJ_PBN3A_SOURCE_PROVENANCE_MATRIX.json`; pinned WEAR commit `65cb6c4f...`; first split training ascending `sbj_1`,`sbj_2`; 18 classes + implicit null; inertial 600/I3D 2048/combined 2648 not acquired; 1.0 s window/0.5 s step; Kinetics-400 pretraining noted; I3D extraction script/checkpoint absent => internal receptive-field/normalization fit scope **UNVERIFIED/flagged** |
| Task 2 | Bounded acquisition + verify sizes/SHA-256/schema/shapes/dtypes/finite/timestamps/participant; report blocker if access restricted | COMPLETE | Public directory access no credentials/agreement; 5 files in authorized private root; annotation 221,596 B + inertial `(5554,600)`/`(7126,600)` float64 + I3D `(5554,2048)`/`(7126,2048)` float64 all verified; `CMJ_PBN3A_DATA_VERIFICATION_SUMMARY.json` status VERIFIED; transfer 268,835,228 B |
| Task 3 | Deterministic temporal acquisition adapter: independent stores, support/availability timestamps, separate annotations, inertial-only default, explicit visual events, exact counts/cost, participant reset, label isolation, reject unauthorized visual, flag unknown/noncausal | COMPLETE | `pbn3a_wear_data.py`, `pbn3a_wear_adapter.py`; strict view and authorization ledger tested; real smoke exact counts 556/713 and cost 1390.0/1782.5 |
| Task 4 | Synthetic fixtures + independent replay without production imports: parity, alignment/isolation, hidden/future invariance, rejection, strides 2/3/5/10 exact counts/budget, determinism/malformed inputs, PB-N1 exchange invariants | COMPLETE | Unit tests **12/12 PASSED** (`CMJ_PBN3A_UNIT_TESTS_RECEIPT.json`); independent replay **12/12 checks `VERIFIED`, failure_count 0**, 254 comparisons/2,269 elements, max errors 0.0, violations 0 vs atol/rtol 1e-10 (`CMJ_PBN3A_INDEPENDENT_REPLAY_RECEIPT.json`) |
| Closeout | Factual report, receipts/resource accounting, governance updates, commit/push | COMPLETE | `CMJ_PBN3A_DATA_QUALIFICATION_REPORT.md`; `CMJ_PBN3A_RESOURCE_ACCOUNTING.json`; `CMJ_PBN3A_VERIFICATION_RECEIPT.json` SHA `954bb07f...`; CPU 0.005 core-h conservative, GPU 0, transfer 268,835,228 B, private 268,840,956 B, temp 14,033,597 B, public <5 MB; final commit/push local=remote verified |
- **Stop:** STOP after PB-N3A; no PB-N3B, research decisions, recommendations, literature review, training, scoring, policy fitting, oracle analysis, HMC/external benchmark, raw video, combined-feature substitution or frozen artifact changes. Historical trackers below preserved.

---

# PROGRESS_TRACKER.md — ACM MM Paper B PB-N2 (COMPLETE — IMPLEMENTATION_VERIFIED)

**Stage:** PB-N2 — Controlled Temporal Acquisition Value Learnability
**Final classification:** **`IMPLEMENTATION_VERIFIED`**; start/expected verified HEAD `1516e9e28097eca272675159e01817f345ff1610`; final closeout commit/push local=remote verified in completion response.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| Freeze | Freeze complete protocol/spec before scoring; reuse frozen PB-N1 unchanged | COMPLETE | `CMJ_PBN2_SPEC_FROZEN.json` SHA `52fa3f22...` status `FROZEN_BEFORE_SCORING`; PB-N1 spec/modules hashes verified unchanged |
| Task 1 | Strict observation interface + sentinel/invariance tests; complete tensors offline only | COMPLETE | `pbn2_observation.py`; `offline_extract_payloads` only in simulator; unit test invariance/sentinel/future rejection/label isolation passed |
| Task 2 | Analytically controlled generator/exact population values; PB-N1 4-fixture cross-check | COMPLETE | `pbn2_generator.py`; C `0.03897674269391627`; Delta ±`-0.7389767426939162`/`+0.6610232573060837`; G_oracle `0.330511628653`; G_available sequence; relations verified; PB-N1 max abs error 0.0 |
| Task 3 | Fixed learned-policy experiment 6 p × 5 seeds × train 4096/test 16384 × 7 arms, OLS, metrics, MSE | COMPLETE | `pbn2_experiment.py`, `run_pbn2_experiment.py`; results JSON `2c60fe60...`, CSV `eb968f63...` 259 rows; no tuning/gates/generator modifications |
| Task 4 | Independent replay without production imports, analytic derivation, closed-form OLS, all decisions/metrics, isolation/budget/reproducibility | COMPLETE | `independent_replay.py`; **15/15 checks, `IMPLEMENTATION_VERIFIED`**, 3,440,640 test decisions validated, max abs `9.2148511043888e-15`, normalized error `5.4205006496e-05`, violations 0 vs atol/rtol 1e-10; receipt `6caa299a...`; unit tests 6/6 PASSED |
| Closeout | Factual report, governance updates, resource accounting, commit/push | COMPLETE | `CMJ_PBN2_IMPLEMENTATION_REPORT.md`; CPU 0.000083910 core-h total (cap 2), GPU 0, acquisition 0 B, temp refs 24,500 B, public <5 MB; final commit/push in completion response |
- **Stop:** STOP after PB-N2; no scientific conclusions, recommendations, literature review, subsequent stages, real/private data, HMC, external benchmarks, neural training, TTA, SIGReg or CMJ-R1. Historical trackers below preserved.

---

# PROGRESS_TRACKER.md — ACM MM Paper B PB-N1 (COMPLETE — IMPLEMENTATION_VERIFIED)

**Stage:** PB-N1 — Budget-Preserving Temporal Acquisition Engine (synthetic implementation only)
**Final status:** **`IMPLEMENTATION_VERIFIED`**; start/expected verified HEAD `35965975de8ec21c6bac2c57818c780cd5754726`; final closeout commit/push local=remote verified in completion response.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| Spec/reference | Freeze implementation specification/config before execution; inspect CAPE/GDFS pinned reference sources for temporal masking/cost and observed-input masking | COMPLETE | `CMJ_PBN1_SPEC_FROZEN.json` SHA `5a51f970...`; CAPE `cd983aec...` `cape/scoring.py`,`cape/deployment.py`; GDFS `e2b6f740...` `dynamic_selection/greedy.py`; inspected hashes recorded; no copies committed |
| Task 1 | Schedule engine: float64 costs, periodic stride/phase schedule, cheap m=0, single-exchange validation/conservation/invalid rejection | COMPLETE | `pbn1_schedule.py`; `test_cost_and_count_conservation`, `test_invalid_action_rejection` PASS; 338/seed valid exchanges |
| Task 2 | Causal history/predictor/utility: H_t excludes future/unobserved/labels; frozen recurrence predictor/masked payload/stable CE; exhaustive exchange utility with full recurrent recompute | COMPLETE | `pbn1_history.py`, `pbn1_predictor.py`, `pbn1_utility.py`, `run_pbn1_production.py`; `CMJ_PBN1_PRODUCTION_RESULTS.json` SHA `143c2315...` |
| Task 3 | Synthetic verification primary fixtures seeds 2027–2029, 10 required test categories, independent replay without production imports, exact masks/counts and atol/rtol 1e-10 | COMPLETE | Unit tests **11/11 PASSED** (`CMJ_PBN1_UNIT_TESTS_RECEIPT.json` SHA `4ec99db5...`); independent replay **16/16 checks**, max abs/rel/normalized errors `0.0`, violations `0`, `IMPLEMENTATION_VERIFIED`; tiny enumeration 5; zero-info max |Delta| 0; hand beneficial/harmful signs verified |
| Closeout | Report, governance updates, resource accounting, commit/push | COMPLETE | `CMJ_PBN1_IMPLEMENTATION_REPORT.md`, `CMJ_PBN1_VERIFICATION_RECEIPT.json`; CPU 0.000666950 core-h total, GPU 0, acquisition 0 B, temp refs 24,500 B, public <5 MB; final commit/push in completion response |
- **Stop:** STOP after PB-N1; no scientific decisions, recommendations, literature review, subsequent stages, real/private data, HMC evaluation, external downloads, model fitting, tuning, TTA, SIGReg or CMJ-R1. Historical trackers below preserved.

---

# PROGRESS_TRACKER.md — ACM MM Paper B CMJ-R0 (COMPLETE — NO_QUALIFIED_DIRECTION)

**Stage:** CMJ-R0 — Paper B Research Redirection and Novelty Audit
**Status:** **`NO_QUALIFIED_DIRECTION`**; start/expected verified remote HEAD `effc16c644d993a5c2ae4a548991a51a49aeea30`; final closeout commit/push local=remote verified in completion response.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| A | Recovery/historical closeout; verify HEAD/worktree; review CMJ-0A–0C3-H-E; preserve classification; reconcile pointwise discrepancy; distinguish regimes | COMPLETE | `CMJ_R0_HISTORICAL_CLOSEOUT.md`; classification `ORACLE_ONLY_HEADROOM — PRACTICAL OPPORTUNITY_NOT_QUALIFIED` preserved; authoritative pointwise `0.16797259` CI `[0.15387424,0.18320781]` reconciled in MEMORY/AGENTS/HANDOFF/PROGRESS/DECISION; frozen artifacts unchanged |
| B | Comprehensive primary-literature audit incl. mandatory refs and 5 official code starting points; URL/venue/code pins | COMPLETE | `CMJ_R0_LITERATURE_EVIDENCE_MATRIX.md/.json` (29 references, all 14 mandatory; pinned commits; unavailable/uncertain explicitly marked; temp public refs ~11.4 MB) |
| C | Compare >=4 substantive directions incl. non-TTA and non-physiological application; synchronization info decomposition/counterexamples | COMPLETE | `CMJ_R0_CANDIDATE_COMPARISON.md` (4 candidates, 7 points each, shared nuisance/private semantics/proxies/latency/smoothing/finite windows, falsification/retirement) |
| D | Ranked recommendation/adversarial novelty review; CMJ-R1 protocol only if justified; independent verification | COMPLETE | `CMJ_R0_RECOMMENDATION.md` **`NO_QUALIFIED_DIRECTION`**, no CMJ-R1 protocol proposed; `CMJ_R0_VERIFICATION_RECEIPT.json`; resource: CPU ≤0.05 core-h (cap 1), GPU 0, acquisition 0 B, public docs <5 MB |
- **Stop:** Stop for researcher review; no CMJ-R1 execution, CMJ-0C3-E, CMJ-0M, CMJ-1, static interventions, SIGReg, experiments, private/cache inspection, validation rescoring or dev_test/sealed access. Historical trackers below preserved.

---

# PROGRESS_TRACKER.md — ACM MM Paper B CMJ-0C3-H-E (COMPLETE — HEADROOM DIAGNOSTICS VERIFIED)

**Stage:** CMJ-0C3-H-E — Intervention Headroom Diagnostic Execution
**Status:** **`CMJ-0C3-H-E COMPLETE — HEADROOM DIAGNOSTICS VERIFIED`**; frozen headroom classification **`ORACLE_ONLY_HEADROOM — PRACTICAL OPPORTUNITY_NOT_QUALIFIED`**; recovery start/expected remote HEAD `5dc10c9033e3d92ad67d4b1b5fbaaf844ab9e764`; final closeout commit/push local=remote verified in completion response.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| A | Recover context/hashes; verify CPU-vs-GPU discrepancy independently; record amendments A/B; re-freeze affected protocol/code hashes; reverify fixtures/provenance/profile | COMPLETE | V2 amendment `CMJ_0C3H_PROTOCOL_AMENDMENT_V2.json`; root cause `VERIFIED_CPU_FP32_ROUNDING_EXPLANATION` (5/5; max-abs CPU fp32 1.1444e-5, exact fp64 1.4902e-5, argmax 0); V2 freeze verification 13/13; amendment verification 9/9; core tests 8/8; profile V2 within 80% caps (CPU 31.35%, private 51.76%, public 75%); original V1/blocker preserved unchanged |
| B | Label-free action computation and amended historical parity preflight; freeze logits before labels | COMPLETE | All 25 actions × 9 streams × 3 seeds × 18,242 epochs CPU-only; endpoints 216 checks passed max-abs 5.722e-6 mismatch 0; historical parity 14/14 groups passed global max-abs 1.1444091796875e-5, argmax 0, normalized violations 0, shapes/order/finite; `CMJ_0C3H_ACTION_LOGITS_FREEZE_RECEIPT.json` SHA `af0f8447...` status `ACTION_LOGITS_FROZEN_BEFORE_LABELS`; file SHA `82e0ccfd...` 246,267,128 B; labels flags false |
| C | Separate label-isolated diagnostic analyzer; fixed controls/actions/oracles/interpolation/disagreement/bootstrap/gates H1–H4 | COMPLETE | V2.1 documented pre-analysis indexing fix (no methodology change; failed analyzer logs preserved); `CMJ_0C3H_VALIDATION_RESULTS.json` SHA `9a22ebc5...` + CSV; H1 FAIL 0.001838 CI `[-0.000447,0.004290]`; H2 FAIL -0.017869 CI `[-0.022832,-0.012843]`; H3 FAIL 0.002005 CI `[0.001366,0.002746]`; H4 PASS deficits -0.000185/-0.010958; pointwise CE diagnostic oracle qualifies gain 0.16797259 CI `[0.15387424,0.18320781]`; classification `ORACLE_ONLY_HEADROOM — PRACTICAL OPPORTUNITY_NOT_QUALIFIED` |
| D | Independent replay without production imports | COMPLETE | `CMJ_0C3H_INDEPENDENT_REPLAY_RECEIPT.json` SHA `7c4fe093...` **VERIFIED 22/22**, failure_count 0, no production imports, labels only after freeze, public-safety/resource/root-cause checks pass |
| Verification/closeout | Final report, resource receipt, memory/planning/Git closeout | COMPLETE | `CMJ_0C3H_FINAL_REPORT.md`, `CMJ_0C3H_RESOURCE_CONSUMPTION_RECEIPT.json`; final commit/push local=remote verified in completion response |
- **Resources actual conservative:** CPU ~0.0646 core-h (cap 0.25; 25.8%); GPU 0; acquisition 0 B; private cumulative 492,682,204 B (cap 1 GB; 49.27%; <800 MB threshold); public `cmj0c3h/` below 2 MB soft cap (actual above 1.6 MB advisory due to 1.04 MB results JSON; no cap increase/coverage reduction); no temp duplicates.
- **Stop:** Stop for researcher review; no CMJ-0C3-E/CMJ-0M/CMJ-1/ridge-grid/refitting/new extraction/dev_test/sealed/online adaptation/SIGReg. Historical blocker tracker below preserved.

---

# Historical PROGRESS_TRACKER.md — ACM MM Paper B CMJ-0C3-H-E (BLOCKED AT PARITY PREFLIGHT; SUPERSEDED)

**Historical stage:** CMJ-0C3-H-E — Intervention Headroom Diagnostic Execution
**Status:** `BLOCKED_HISTORICAL_PARITY_TOLERANCE_UNRESOLVED`; expected/verified base remote HEAD `7bd114b81787ddf8364e2d606155eaa4bab9dabb`; final closeout commit/push local=remote verified in completion response.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| Task 0 | Freeze exact formulas/actions/tie order/selection procedure/code hashes/scientific gates after approved amendments | COMPLETE | `CMJ_0C3H_PROTOCOL_FROZEN.json` SHA `25a10688...`; `CMJ_0C3H_PROTOCOL_FREEZE_VERIFICATION.json` **11/11 VERIFIED**; core tests 7/7; workload profile within 80% caps (projected CPU 0.0227 core-h, private 271 MB, public 1.5 MB, GPU 0, acquisition 0) |
| Tasks 1–2 | Verify provenance, profile, parity historical arms, compute action logits, verify endpoints/masking/predictors/alignment, freeze before labels | **BLOCKED at parity preflight** | Provenance passed; all 25 actions CPU-computed; endpoint identities passed; exact argmax parity 0 mismatches across 13 groups; **max_abs `1.907e-5` > frozen `1e-5`** (13/13 groups); exact float64 CPU max_abs `1.526e-5` vs saved GPU float32 proves GPU rounding root cause; no GPU allowed; failures preserved privately; public blocker report/receipt |
| Task 3 | Separate label-isolated analyzer, headroom/oracles/CFFA/retention/disagreement/gates | **NOT EXECUTED (blocked)** | Validation labels not opened; analyzer not run; action logits not frozen; H1–H4/classification not computed |
| Task 4 | Independent replay | **NOT EXECUTED (blocked)** | Frozen replay script not run; zero failures not claimed |
- **Resources actual conservative:** GPU 0 h; acquisition 0 B; failed compute ~30 s CPU (conservative 0.01 core-h); total far below CPU ≤0.25 core-h cap; private new root ~246 MB failed artifacts (<400 MB 80% bound); public cmj0c3h ~0.36 MB (<2 MB soft cap); labels unopened.
- **Stop:** Await researcher decision on compatible parity tolerance criterion / authorized resolution before any further execution; no CMJ-0C3-E/CMJ-0M/CMJ-1/online adaptation/SIGReg.

---

# PROGRESS_TRACKER.md — ACM MM Paper B CMJ-0C3-H-P (PREPARATION COMPLETE; STOP FOR RESEARCHER APPROVAL)
**Stage:** CMJ-0C3-H-P — Intervention Headroom Qualification (preparation only)
**Status:** `VERIFIED_PREPARATION_ONLY_AWAITING_RESEARCHER_APPROVAL` (26/26 checks, failure_count 0); base/expected remote HEAD `7e1695a31674bee5a7de76b2463a8543664cb9ea`; final closeout commit/push local=remote verified in completion response.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| Task 1 | Audit closeout: read AGENTS/MEMORY/CMJ-0C2/0C3 protocols/reports/receipts; document independent-review findings; verify private artifacts/provenance; preserve drafts/receipts/frozen CMJ-0C2 | COMPLETE | `CMJ_0C3H_AUDIT_AMENDMENT.md`; `CMJ_0C3H_READINESS_REPORT.md`; private provenance 3/3 checkpoints, 16/16 models, 12/12 features, 6/6 outputs, 2/2 fit metadata, 0 mismatches; validation labels 20/20 present unopened; original CMJ-0C3-P/CMJ-0C2 hashes unchanged |
| Task 2 | Literature review: task-aware modality selection, uncertainty-aware fusion, partial latent reconstruction, decision-theoretic recovery, multimodal TTA; direct preemption/gaps/mathematical assumptions | COMPLETE | `CMJ_0C3H_LITERATURE_REVIEW.md`; verified DOIs/official repos (MMIN, SMIL, MultiMAE, TENT, conformal-risk); high preemption/novelty risk, diagnostic gap identified |
| Task 3 | Prepare CPU-first diagnostic protocol: Source-Only/quality-guided ridge, mask/full/partial α, corruption-oracle, label-informed CE vs Macro-F1 oracles, headroom/disagreement/retention/sensitivity metrics, safeguards, gates, verification, separate ridge-grid substudy | COMPLETE (proposal only) | `CMJ_0C3H_PROTOCOL_PROPOSAL.md/.json`; `CMJ_0C3H_GAP_REPORT.md`; 21 unique actions; 9 streams; 10 unresolved decisions; gates H-P0..P4/H-DEC-01/02; proposed caps CPU ≤0.25 core-h, GPU 0, storage ≤500 MB |
| Verification | Preparation verification receipt, public-safe scan, resource accounting, memory/planning updates, Git closeout | COMPLETE | `CMJ_0C3H_PREPARATION_VERIFICATION.json` 26/26 VERIFIED; `MEMORY.md`/`AGENTS.md`/handoff/decision/progress/storage updated; commit/push verified |
- **Resources (preparation):** GPU 0 h; dataset acquisition 0 B; CPU conservative 0.05 core-h (cap 0.25); public artifacts ~0.17 MB including receipt; no labels opened/refit/feature extraction/validation scoring. Proposed execution caps CPU ≤0.25 core-h, GPU 0, private storage ≤500 MB, acquisition 0; projection CPU ≤0.10 core-h, storage ≤300 MB; profile-first stop >80%.
- **Stop:** **Stop for researcher approval.** No CMJ-0C3-H-E, CMJ-0C3-E, CMJ-0M or CMJ-1 until all 10 unresolved decisions are resolved and a separately frozen protocol is approved.

---

# PROGRESS_TRACKER.md — ACM MM Paper B CMJ-0C3-P (PREPARATION COMPLETE; STOP FOR RESEARCHER APPROVAL)
**Stage:** CMJ-0C3-P — Structured Cross-Modal Reliability Qualification (preparation only)
**Status:** `VERIFIED_PREPARATION_ONLY_AWAITING_RESEARCHER_APPROVAL` (27/27 checks, failure_count 0); base/expected remote HEAD `ede556d37c26b83cfc89884277a623df35fad506`; final closeout commit/push local=remote verified in completion response.
| Task | Required work | Status | Evidence |
|---|---|---|---|
| Task 1 | Historical audit: provenance, ridge λ=1000, MLP epoch-zero/trajectories/checkpoint restoration, localization decomposition | COMPLETE | `CMJ_0C3_HISTORICAL_AUDIT.md/.json`; historical hashes verified unchanged; 12/12 boundary λ=1000, 12/12 MLP best=argmin, 6/12 best at epoch 0; EEG_noise missed 0.263906 vs wrong 0.098073; no refit/rescoring |
| Task 2 | Literature/mathematical qualification: multimodal fault isolation, pairwise consistency, structured attribution, block-sparse identifiability, desync, robust fusion, preemption | COMPLETE | `CMJ_0C3_LITERATURE_REVIEW.md`; `CMJ_0C3_MATHEMATICAL_ANALYSIS.md`; verified DOIs/official docs; high novelty/preemption risk documented |
| Task 3 | Prepare CMJ-0C3-E protocol proposal: arms C0–C5, existing+5 new corruption families with exact operators/severities/marginal checks, source-only calibration/matched FPR/localization/recovery/clean preservation/gates/verification | COMPLETE (proposal only) | `CMJ_0C3_PROTOCOL_PROPOSAL.md/.json`; `CMJ_0C3_GAP_REPORT.md`; 59 conditions; Q=27; proposed gates D3/L3/I3/E3/S3; 12 unresolved decisions; quality-guided ridge baseline; separate ridge-grid substudy |
| Verification | Preparation verification receipt, public-safe scan, resource accounting, memory/planning updates, Git closeout | COMPLETE | `CMJ_0C3_PREPARATION_VERIFICATION.json` 27/27 VERIFIED; `MEMORY.md`, `AGENTS.md`, handoff/decision/progress/storage records; commit/push verified |
- **Resources (preparation):** GPU 0 h; dataset acquisition 0 B; CPU conservative 0.10 core-h (cap 0.5); public artifacts ~0.2 MB; no real-data extraction/refitting/validation scoring. Proposed execution caps 2 concurrent A6000 GPUs, ≤2 h GPU, ≤8 CPU core-h, ≤2 GB storage, zero acquisition; pre-profile projection GPU 0.20 h, CPU 3.0 core-h, storage 800 MB; stop if >80% caps.
- **Stop:** **Stop for researcher approval.** Do not initiate CMJ-0C3-E, CMJ-0M or CMJ-1 until all 12 unresolved decisions are resolved and a separately frozen protocol is approved.

---

# PROGRESS_TRACKER.md — ACM MM Paper B CMJ-0C2 (COMPLETE; STOP FOR RESEARCHER REVIEW)
**CMJ-0C2 closeout classification:** **`CMJ-0C2 COMPLETE — FEASIBILITY DIAGNOSTICS VERIFIED`**
**Canonical frozen protocol:** SHA `221dcadf...` (17/17 decisions +11 amendments; 15/15 freeze verified); start HEAD `376db5f6...`; final commit/push local=remote verified.
| Task | Status | Evidence |
|---|---|---|
| Task 0 final protocol/code/profile freeze | COMPLETE | frozen protocol/role manifest/profile/fixture/code hashes; corrected prep verifier v2; pre-scoring implementation fixes documented/preserved |
| Task 1 extraction/quality | COMPLETE | canonical job 15460713; parity logit/gate 0.0, argmax mismatch 0, state immutable, quality constant kurtosis 0/finite, labels not loaded |
| Task 2 fit/calibration + supervised source features + model freeze | COMPLETE | fit predictors/remaining classifiers/probes/detectors; 16 model/calibration +12 feature files frozen before scoring; validation untouched |
| Task 3 validation scoring/analysis/gates | COMPLETE | score freeze labels-loaded false, clean-latent parity 0.0; deterministic analyzer exit0; gates P/R/D PASS, L/E/S FAIL |
| Task 4 independent replay/closeout | COMPLETE | independent replay job 15460754 26/26 VERIFIED; reports/results/CSV/resource receipt/memory/planning/Git closeout |
- **Resources actual:** 11 Slurm jobs, GPU 0.4594 h, CPU 0.5742 core-h incl. conservative local 240 s, storage 1,297,924,046 B private+public, acquisition 0, max concurrent GPUs 1.
- **Stop for researcher review.** Do not initiate CMJ-0M or CMJ-1; no dev_test/sealed access, retraining, online adaptation, SIGReg or CM-JEPA-TTA.

---

# PROGRESS_TRACKER.md — ACM MM Paper B CMJ-0C2 Execution (Active; Task 0 Frozen)
**Current stage:** CMJ-0C2 final protocol freeze and sequential execution (Task 0 complete; Tasks 1–4 in progress).
**Protocol SHA:** `5f08425f0975b9b5bd43f4e54020dd7b3cd31133c369f909c68a3647a5acee15`; freeze verification 15/15 VERIFIED; role manifest fit54/select18/calibrate18/validation20 PCG64(2041).
**Profile (job 15460574):** projected GPU 0.2673 h / 2 h (13.4%), CPU 1.5 / 8 core-h (18.75%), storage 1.5807 GB / 2 GB (79.0%, within 80% rule); failed profile job 15460566 preserved/fixed.
| Task | Status | Evidence |
|---|---|---|
| Task 0 protocol/code/profile freeze | COMPLETE | frozen protocol, amendments, role manifest, 21 code hashes, 15/15 verifier, fixture parity artifacts, corrected prep verifier v2 |
| Task 1 extract embeddings/quality | IN PROGRESS | scripts frozen; execution pending |
| Task 2 fit predictors/classifiers/calibration + supervised source features + freeze models | PENDING | scripts frozen; fit/calibration outputs must freeze before validation scoring |
| Task 3 validation scoring/analyzer/gates | PENDING | labels only post-score; gates P/R/D/L/E/S |
| Task 4 independent replay/closeout | PENDING | standalone replay no production imports; reports/resource/docs/Git |

---

# PROGRESS_TRACKER.md — ACM MM Paper B CMJ-0C2-P (`codex/acmmm-robust-fusion`)

**Current stage:** **CMJ-0C2-P — CROSS-MODAL FEASIBILITY PROTOCOL PREPARATION (COMPLETE; STOP FOR RESEARCHER APPROVAL)**
**Verified start HEAD/remote:** `e2c91cac3ed167f496956ef886576556dc0d87d3`; final prep commit/push verified local = remote.
**Preparation state:** **No CMJ-0C2 execution authorized.** Resolution required for 17 unresolved scientific decision IDs; proposal not frozen.
**Preparation resources:** CPU 0.008333 core-h conservative (cap 0.25), GPU 0, acquisition 0, no Slurm jobs.

| CMJ-0C2-P task | Status | Deliverable / evidence |
|---|---|---|
| Task 1 — Recovery and CMJ-0C1 report correction | **COMPLETE** | Start HEAD/remote/worktree verified; read AGENTS/MEMORY/CMJ-0B/0C1 protocols/final reports/receipts; corrected only CMJ-0C1 final report §4 textual grouping for C5_a0p1 (useful gain +0.013432 fails, EEG-noise residual −0.052876, deficit 0.0394) with correction note; all numerical results/receipts unchanged; verifier checked exact report diff and results hash |
| Task 2 — Exact CMJ-0C2 protocol proposal/unresolved decisions | **COMPLETE** | `acmmm/paper_b/cmj0c2/CMJ_0C2_PROTOCOL_PROPOSAL.json` (draft not frozen, all execution flags false, 17 unresolved decisions), `CMJ_0C2_PROTOCOL_PROPOSAL.md`, `CMJ_0C2_GAP_REPORT.md`; exact methodology, hyperparameters, leakage guards, verification plan, official refs/custom control distinction, resource estimates and proposed screens |
| Preparation verification | **COMPLETE** | `verify_cmj0c2_preparation.py` + `CMJ_0C2_PREPARATION_VERIFICATION.json`: **15/15 VERIFIED**, failure_count 0; failed first key-typo attempt preserved privately; no experimental/private outputs under public cmj0c2 |
| Persistent memory / Git synchronization | **COMPLETE** | MEMORY/AGENTS/HANDOFF/DECISION_LOG/PROGRESS_TRACKER/DATA_STORAGE_LEDGER updated; public-safe IDs/docs committed/pushed; local=remote HEAD verified |

- **Next action / stop:** Researcher resolves 17 unresolved decisions (`SPLIT-01`, `SEED-01`, `FEAT-01`, `PRED-01`, `PRED-02`, `PRED-03`, `CTRL-01`, `CAL-01`, `CAL-02`, `DET-01`, `DET-02`, `DET-03`, `REC-01`, `REC-GUIDE-01`, `LAT-01`, `SCR-01`, `STAT-01`), approves/amends proposed defaults and future caps, then authorizes protocol freeze/execution. **Stop; do not execute CMJ-0C2 experiments, CMJ-0M or CMJ-1.**

---

# PROGRESS_TRACKER.md — ACM MM Paper B CMJ-0C1 (`codex/acmmm-robust-fusion`)

**Current stage:** **CMJ-0C1 — NORMALIZATION FAILURE MECHANISM QUALIFICATION (COMPLETE; STOP FOR RESEARCHER REVIEW)**
**CMJ-0C1 closeout classification:** **`CMJ-0C1 COMPLETE — MECHANISM DIAGNOSTICS VERIFIED`**
**Start HEAD (local = remote):** `1a5e9953aff28e3e1aabbde9cbbfcdb51107733b` (CMJ-0B accepted complete); protocol/implementation milestone `4fac6417...`; final closeout commit/push verified local = remote.
**Resources:** GPU 0.8483 h (cap 1.5), CPU 0.9036 core-h incl. conservative local 120 s (cap 4.0), private+public storage 60,561,581 B (<500 MB), new acquisition/download 0.

| CMJ-0C1 task | Status | Deliverable / evidence |
|---|---|---|
| Task 0 — Recovery and protocol freeze | **COMPLETE** | Start HEAD/checkpoint hashes/cache manifest/partition isolation verified; protocol SHA `1feebbc0...`; freeze verification **18/18 VERIFIED**; historical receipts unchanged |
| Task 1 — Controlled comparisons implementation/verification | **COMPLETE** | C0-C5 + mixture alphas 0.1/0.25/0.5 implemented; synthetic tests **7/7 OK**; fixture parity C0 `9.3e-9`, C1/C3 `0.0`, mixture endpoints `0.0`; failed pre-fix profile job `15459603` preserved and fixed; successful profile `15459604`; profile estimate 0.666 GPU-h |
| Task 2 — Validation-only evaluation | **COMPLETE** | Job `15459612` exit 0 (A6000 50:22 wall, max RSS 2,668,976 KB); 20 validation subjects/18,242 epochs; 10 candidates ×3 seeds ×4 streams block16 + secondary C0/C1/C3 blocks 4/64 clean regimes; labels not loaded by evaluator; no dev/sealed access |
| Task 3 — Analysis and independent verification | **COMPLETE** | Deterministic analyzer outputs `CMJ_0C1_VALIDATION_RESULTS.json`/CSV/private analysis; participant bootstrap PCG64(2030) 10k; independent replay job `15459700` **VERIFIED 19/19 checks**, failure_count 0 (no production evaluation/normalization/metric imports); all candidate contrasts/recovery/screening/diagnostics verified |
| Persistent memory / Git synchronization | **COMPLETE** | Final report, public artifacts, memory/AGENTS/HANDOFF/DECISION_LOG/PROGRESS_TRACKER/DATA_STORAGE_LEDGER updated; final commit/push and local=remote HEAD verification performed |

- **Key screening result:** No candidate satisfies all three primary screens simultaneously (C2 clean recovery 0.9859 but deficit 0.0153 and EEG_noise failure −0.0458; C4_a0p1 recovery 0.9412/useful gain +0.0361/no residual failure but deficit 0.0261; C5_a0p1 recovery 0.9111 but deficit 0.0394/useful gain 0.0134/noise failure; C1/C3 majority N2 collapse not recovery).
- **Stop/prohibited:** Do not initiate CMJ-0C2, CMJ-0M or CMJ-1; no dev_test/sealed access, retraining, tuning, post-freeze methodology changes or CM-JEPA-TTA. Stop for researcher review.

---


---

# PROGRESS_TRACKER.md — ACM MM Paper B CMJ-0B (`codex/acmmm-robust-fusion`)

**Current stage:** **CMJ-0B-C — FINAL CLOSEOUT AND FOCUSED FIDELITY AUDIT (COMPLETE; STOP FOR RESEARCHER REVIEW)**
**CMJ-0B-C closeout classification:** **`CMJ-0B COMPLETE — PROBLEM QUALIFIED AND IMPLEMENTATION VERIFIED`**
**Frozen progression classification:** **`PROBLEM QUALIFIED — CONVENTIONAL TTA FAILURE ESTABLISHED`**
**Start/prior milestone HEAD (local = remote):** `2dc421b59940994ef6d44cbc2a116934c13580ce`; final closeout commit/push verified local = remote on `codex/acmmm-robust-fusion`.
**Resources:** CPU 2.1944 coreh cumulative incl. closeout job `15459495` (2.2056 incl. conservative local estimate; cap 24.0), GPU 0.99 h (cap 6.0), derived private storage 11,289,529,625 B (<15 GB), new dataset acquisition 0.

| CMJ-0B task | Status | Deliverable / evidence |
|---|---|---|
| Task 0 — Protocol recovery and freeze | **COMPLETE** | Final protocol SHA `56634986...` all 29 decision IDs resolved; verification 19/19 VERIFIED; Task 0 raw/partition checks preserved (26/26); exact parameter count 727,173 |
| Task 1 — Deterministic preprocessing | **COMPLETE** | 130 authorized subjects / 117,227 epochs (80,698 / 18,242 / 18,287); labels separate int8 `.npy`; zero sealed access; synthetic and representative independent raw→cache parity verified |
| Task 2 — Shared source-model training | **COMPLETE** | Seeds 2027/2028/2029 best epochs 6/8/6, val primary F1 0.727716/0.740851/0.729326; training 852.7 s; checkpoint hashes frozen/verified; no dev access |
| Task 3 — Conventional TTA fidelity | **COMPLETE** | Source-Only/BN-Adapt/Tent-PU only; official Tent BN2d→BN1d parity 0.0; Tent-PU K=1 parity 0.0, K=3 difference 0.0395235 documented; production tests 18/18 OK |
| Task 4 — Validation tuning / eval freeze | **COMPLETE** | Validation-only 6-config grid; selected K=1 LR 1e-4/1e-4/3e-4; `CMJ_0B_EVAL_CONFIG_FROZEN.json` SHA `7bca74e8...` frozen before dev scoring |
| Task 5 — Development-test qualification | **COMPLETE** | One-shot dev scoring 20 subjects/18,287 epochs; Source-Only clean chron 0.746462; BN-Adapt/Tent-PU chron 0.306670/0.304298; chronology interactions −0.425194/−0.429273 PASS; gate1/2/3 PASS; final progression classification `PROBLEM QUALIFIED — CONVENTIONAL TTA FAILURE ESTABLISHED` |
| Task 6 — Independent replay / progression gate | **COMPLETE** | Independent replay v2 and final v3 (job `15459495`, 40 s) **26/26 VERIFIED**, failure_count 0; failed v1 preserved privately with documented verifier-only causes |
| CMJ-0B-C focused fidelity audit / closeout | **COMPLETE** | `CMJ_0B_FOCUSED_FIDELITY_AUDIT_REPORT.md`; 12/12 artifact checks + 6/6 synthetic checks PASS; no material discrepancy; audit-harness failed v1 preserved; `CMJ_0B_FINAL_REPORT.md`; memory/planning/Git closeout; stop for researcher review |

- **Prohibited/next:** Do not initiate CMJ-0C, CMJ-0M, CMJ-1 or implement CM-JEPA-TTA/SIGReg/SAR/EATA/READ/ATTA. Stop for researcher review.

---

# Historical PROGRESS_TRACKER.md — ACM MM Paper B CMJ-0A (`codex/acmmm-robust-fusion`)

**Current stage:** **CMJ-0A — HMC DATA AND ENVIRONMENT QUALIFICATION (COMPLETE; STOP FOR RESEARCHER REVIEW)**
**Final classification (exactly one):** **`DATA AND ENVIRONMENT QUALIFIED`** (documented anomalies for researcher review; no silent repair/exclusion/preprocessing)
**Verified start HEAD (local = remote):** `0ebaf8a07cda9b31ed8988cf42b5e834af2bac07`
**Scope:** bounded HMC acquisition (130 nonsealed subjects only), data QA, environment qualification, reproducibility repairs; no training/adaptation objective/predictive evaluation; no sealed-subject access. CMJ-0P accepted as completed audit; original `BLOCKED — TECHNICAL ISSUES UNRESOLVED` classification and receipts preserved.
**Caps:** CPU 8 core-hours; GPU 0.25 GPU-hours smoke only; network 20 GB; new persistent storage 20 GB; no full archive/duplicated raw caches.
**Stop state:** stop for researcher review after CMJ-0A; do not initiate CMJ-0B, source training, TTA experiments, hyperparameter selection or sealed-test access.

| CMJ-0A task | Status | Deliverable / evidence |
|---|---|---|
| Task 0 — Repository recovery + CMJ-0P portability repair | **COMPLETE** | Start HEAD/clean/remote verified; CMJ-0P persistent private refs (79 artifacts, 462,480 B) hash-matched; `verify_cmj0p_portable.py` fresh run **64/64 VERIFIED**, original CMJ-0P files unchanged; receipt `CMJ_0P_PORTABILITY_REPAIR_RECEIPT.json`; approved CMJ-0A scope recorded |
| Task 1 — Environment qualification | **COMPLETE** | Slurm CPU/GPU compute-node probes (`env_probe.py`, receipts under `.../paper-b/cmj0a/receipts/env/`); Python 3.11.4 stack verified; MNE synthetic EDF parse passed; CPU bitwise determinism + PCG64 repeat; GPU A6000 forward/backward + exact 0.0 repeat diff; report `CMJ_0A_ENVIRONMENT_QUALIFICATION_REPORT.md`; CPU `0.0144 coreh`, GPU `0.0164 GPUh` |
| Task 2 — Subject identity + partition freeze | **COMPLETE (FROZEN BEFORE ACQUISITION)** | Official v1.1 manifest + subject-level aggregate basis; `HMC_FROZEN_PARTITION_MANIFEST.json` SHA `d530c490...`, payload SHA `936543aa...`, NumPy 2.4.2 PCG64(2027), counts 90/20/20/21; independent `replay_partition.py` **17/17 VERIFIED**; `sealed_guard.py`/`test_sealed_guard.py` **6/6 pass** before download; scripts `generate_partition.py` + `replay_partition.py` + guard committed |
| Task 3 — Bounded HMC acquisition | **COMPLETE** | Only 130 nonsealed subjects/390 allowlisted files acquired into private `.../paper-b/cmj0a/raw/`; 390/390 SHA-256 verified, 0 failures, total `14,425,265,765 B`; exact raw allowlist 0 missing/extra/partial; zero sealed paths/access; no full archive/checkpoint; `HMC_ACQUISITION_AND_PROVENANCE_MANIFEST.json`, `acquire_hmc.py`; job `15456125` |
| Task 4 — Recording and annotation QA | **COMPLETE** | All 130: 8 channels/256Hz/uV/ranges/header-size 130/130; durations 3.9178–10.9303 h mean 7.5179; 0 nonfinite/0 constant; 117,487 txt rows/0 malformed; timestamp alignment 130/130 (`0.050001s` tolerance); 30-s stage duration/grid 130/130; EDF+ TAL vs txt 130/130; source-train mapping W=14087/N1=8956/N2=29051/N3=16515/R=12089; val/dev stage values withheld; anomalies: clipping 19,571,917/7,205,675,008 samples (0.27162%), severe ECG SN098 99.9945%/SN036 74.04%, half-range jumps 119/130 recs, Lights-on nonzero durations SN034 0.67s/SN095 0.41s; report `CMJ_0A_RECORDING_AND_ANNOTATION_QA_REPORT.md`, summary JSON; job `15456163` |
| Task 5 — Independent verification | **COMPLETE** | `replay_cmj0a_independent.py` (no production imports) job `15456179` **26/26 VERIFIED**, failure_count 0; all 390 hashes independently verified, exact partition/sealed isolation, synthetic EDF/annotation fixtures, all 130 headers/annotations, source-train mapping, representative MNE/signal recompute, env/resource checks; synthetic unittest v2 **4/4 pass**; failed v1/pre-tolerance-fix receipts preserved privately; reports `CMJ_0A_INDEPENDENT_VERIFICATION_REPORT.md`, `CMJ_0A_SEALED_ACCESS_VERIFICATION_REPORT.md` |
| Persistent memory / Git synchronization | **COMPLETE** | Memory/planning/ledger updated; verified milestone commits/pushes and remote HEAD equality checks performed |

---

# Historical PROGRESS_TRACKER.md — ACM MM Paper B CMJ-0P (`codex/acmmm-robust-fusion`)

**Historical stage:** **CMJ-0P — TECHNICAL PREPARATION AND IMPLEMENTATION-FIDELITY AUDIT (COMPLETE; STOP FOR RESEARCHER REVIEW)**
**Verified start HEAD (local = remote):** `74c38ea343bd9b32e861be5b2eaf27b34fe54a3b`; Task-0 record commit `a59200103d16c45ae538f28904b44792e93e63d5`
**Active research candidate:** CM-JEPA-TTA (synchronous EEG/EOG/EMG/ECG); CMST closed; HMS deferred; historical artifacts preserved.
**Final classification (exactly one):** **`BLOCKED — TECHNICAL ISSUES UNRESOLVED`** (deliverables/verification complete; open technical gates listed in readiness report and `DECISION_LOG.md` PB-D-032).
**Stop state:** stop for researcher review after CMJ-0P; no CMJ-1, training, real-data scoring, dataset/checkpoint acquisition, unapproved objective implementation, or sealed-test access.

| CMJ-0P task | Status | Deliverable / evidence |
|---|---|---|
| Task 0 — Repository/context recovery, skills, ACCRE inspection | **COMPLETE** | Clean branch/HEAD = remote verified; AGENTS/MEMORY/planning/CMST-0V closeout read; skills activated via skill loader; ACCRE partitions/jobs/storage/Python env inspected; start commit `a592001...` pushed, remote verified |
| Task 1 — HMC dataset technical contract | **COMPLETE (with data-access gates)** | `acmmm/paper_b/cmj0p/CMJ_0P_HMC_TECHNICAL_CONTRACT.md`; official v1.1/DOI/CC BY 4.0, 151 IDs/exclusions, 8 channels/256 Hz, AASM 30-s stages, 12.9/15.7 GB; metadata-only `12,011 B`; zero recordings/headers/annotations; units/header/annotation/subject-uniqueness gates explicitly listed |
| Task 2 — Official reference implementation audit | **COMPLETE** | `CMJ_0P_OFFICIAL_REFERENCE_IMPLEMENTATION_AUDIT.md` + `CMJ_0P_SOURCE_PROVENANCE_MANIFEST.json`; six pinned official repos (LeJEPA, Tent, SAR, EATA, READ, ATTA IJCAI-2024 resolved) with exact SHAs/source files (`407,249 B`), objectives/params/normalization/optimizer/reset/dependencies; SIGReg projection/ECF/weights/normalization/batch/gradient deep-dive; license gaps recorded |
| Task 3 — Implementation readiness & verification | **COMPLETE; CLASSIFIED BLOCKED** | `CMJ_0P_IMPLEMENTATION_READINESS_REPORT.md`, `CMJ_0P_INDEPENDENT_VERIFICATION_REPORT.md`, `CMJ_0P_RESOURCE_CONSUMPTION_RECEIPT.json`, `verify_cmj0p.py`; harness fresh run `status=VERIFIED`, `59/59` checks, `failure_count=0`, wall `2.42 s`, CPU `3.60 s=0.0010 coreh`, peak RSS `607,840 KB`; SIGReg CPU synthetic probe passed; unresolved gates: HMC header/uniqueness, licenses, env deps, ATTA external reproducibility, unapproved formulation |
| Persistent memory / Git synchronization | **COMPLETE** | Root `MEMORY.md`, `HANDOFF.md`, `DECISION_LOG.md` (PB-D-031..032), `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md` updated; verified milestone commit/push and remote HEAD equality checks performed |

---

# Historical PROGRESS_TRACKER.md — ACM MM Paper B CMST-0 / CMST-0V (`codex/acmmm-robust-fusion`)

**Branch:** `codex/acmmm-robust-fusion`
**Worktree:** `.work/acmmm-robust-fusion`
**Verified CMST-0V Start / CMST-0 Closeout HEAD:** `679a8b51b8495d75ee88c579d20e19cad6f89d25`
**Current Stage:** **CMST-0V COMPLETE (TASKS A/B/C EXECUTED, REPLAY VERIFIED, REPORTS COMPLETE); STOP FOR RESEARCHER REVIEW.**
**Exact Final Conclusion:** **`FUNDAMENTAL RANKING AMBIGUITY ESTABLISHED`**
**CMST-0 Preserved Decision:** **`TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`**
**Scope:** bounded CMST-0V synthetic follow-up only; OOG-1/`TIL-2` remain blocked; no literature review/research directions/new architectures/real-data scoring/CMST-1.

| CMST-0V task | Status | Deliverable / evidence |
|---|---|---|
| 0. Verify worktree/branch/HEAD/remote/clean; read AGENTS/pilot rules/MEMORY/CMST-0 artifacts; activate skills | **COMPLETE** | Clean branch at expected `679a8b51...` = remote; rules/planning/CMST-0 read; skills activated via skill tool; start recorded |
| Freeze CMST-0V protocol before execution | **COMPLETE** | `acmmm/paper_b/cmstv/CMST_0V_PROTOCOL_FREEZE.md` commit `84d99d13...`, SHA `c301d3e9...`; commit/push/remote verified; planning/memory/ledger updated |
| Task A. Exact binary-support bounds on 270 full-train b≥2 cells | **COMPLETE** | Frozen formula + sorted block coefficients; 270/270 computed; 183,241 block patterns exhaustive/0 mismatches; observed parity `0.0`, formula parity `≤1.665e-16`; 16/16 applicable small fixtures pass (206 completions); exact certs **1/270 (0.3704%; seed30012 informative b2 negative)**; genuine opposite ambiguity **269/270 (99.6296%)**; ties **0**; historical methods 0/270 certs, 0 containment violations, each recovered 1; exact width mean `0.312687` vs joint `0.469914` (gap `0.157227`); private results + `CMST_0V_ANALYTICAL_FINDINGS.md` |
| Task B. Constructive non-identifiability search on 30 primary cells | **COMPLETE** | Frozen 16 inits/seed, exact conditional test opt, up to 3 swap sweeps/init; no hidden-label guidance (guard passed); 168,384 candidates/106,082 accepted/1,440 sweeps; **PROVABLY AMBIGUOUS 30/30 (100%)**, **UNRESOLVED 0/30**; best-min Δ range `[-0.285479,-0.160470]`, best-max `[+0.075130,+0.244961]`; 60/60 constructed witnesses verified binary/Az=c/direct risk/opposite sign 0 violations; 25/30 criterion PASS → original G1 20% gate unattainable (0/30=0% max); private witnesses/results |
| Task C. Erratum, tests, independent replay, reports, Git sync | **COMPLETE** | `CMST_0_ERRATUM_KRONECKER_ORDERING.md` (historical freeze not rewritten, notation fix `L_obs⊗I_T`, production/replay behavior verified correct); combined tests **27/27 pass** (~1.08 s); independent replay `cmst0v_replay.py` (no production `cmst0v` imports; AST guard pass) receipt **`VERIFIED`, failure_count 0**, 270 Task A cells bound diff `0.0`, 16 small fixtures/206 completions, 30 Task B seeds re-searched, 60 witnesses verified, candidate/accepted/sweep totals exact, erratum 2/2, decision matches, max diffs `≤5.76e-16`/formula `≤1.67e-16`; reports `CMST_0V_ANALYTICAL_FINDINGS.md`, `CMST_0V_INDEPENDENT_REPLAY.md`, `CMST_0V_FINAL_REPORT.md`; preserved failed pre-execution attempt; final docs milestone committed/pushed remote verified |
| Persistent memory/planning/Git sync | **COMPLETE** | Root `MEMORY.md`, `HANDOFF.md`, `DECISION_LOG.md` (PB-D-028..030), `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md` updated; stop state recorded |

## Historical State Preserved

- CMST-0 complete at start HEAD `679a8b51b8495d75ee88c579d20e19cad6f89d25`; decision `TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`; historical private `cmst0/` artifacts read-only and hashes re-verified unchanged; historical protocol freeze SHA `7b8e8c46...` unchanged (erratum separate file). B0/B1A/OOG-0 preserved; OOG-0 historical decision `OOG PHENOMENON QUALIFIED — METHODOLOGICAL GAP UNRESOLVED`; OOG-1 and `TIL-2` blocked.

## CMST-0V Resource Accounting (Final)

- **GPU-hours:** `0` (cap `0`); **new dataset/checkpoint downloads:** `0`; **CMST-1:** No.
- **CPU:** production wall `7.10 s`, CPU `6.994748 s = 0.0019430 coreh`, peak RSS `112,972 KB`; independent replay wall `6.5748 s`, CPU `6.518901 s = 0.0018108 coreh`, peak RSS `113,000 KB`; combined exact `13.513649 s = 0.0037538 coreh` (cap `1.0`); failed pre-execution attempt/test overhead negligible/well below `0.01 coreh`. No active jobs.
- **New private storage under `.../paper-b/cmst0v/`:** `1,245,286 B` apparent (~`1.19 MiB`; cap `100 MB`), including freeze/results/public-summary/witnesses/resource/replay receipts and preserved failed-attempt folder; historical `cmst0/` untouched.
- **Fresh tests:** combined CMST-0 + CMST-0V unit suite **27/27 pass**; **failed artifact preserved privately:** `failed_runs/attempt1_failed_aggregation_keyerror/cmst0v_failed_receipt_v1.json` (pre-execution aggregation key error; not accepted evidence).
