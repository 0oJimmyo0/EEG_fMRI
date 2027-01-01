# PB-S2D0-R3V-R Report — Independent Verification Repair

## Scope & Provenance
- **Start HEAD:** `0aad8ccc0aedfba5fc76a76c1cdc29d761f24b84` (`codex/acmmm-robust-fusion`)
- **Freeze HEAD (pre-execution):** `312d569ade39a0e9be2c153979ca04ca7d795591`
- **Cohort:** WEAR `sbj_1..17` (`sbj_0` strictly sealed), 4 rotations, 5 seeds `[42, 1027, 3407, 67, 666]`, all 7 delay regimes. Zero new training.

## 1. Repaired Zero-Production-Import Verification (`CMJ_PBS2D0R3VR_VERIFY_RECEIPT.json`)
Repairs both PB-S2D0-R3V verification defects:
- **Zero reuse of production temporal metrics** (replaces `pbs2d0r3v_standalone_verify.py` lines 386–423): independently executes saved `FrozenIMU`, `SourceFusionHead`, `SurvivalGate`, and `UtilityMLP` checkpoints, computes `d=0` synchronized multimodal posteriors, selects `pf_const_alpha_fixed`, reconstructs **EMA** and **bounded-survival memory**, post-integration BG logit adjustment, full `policy_fit IID` grid selection and feasibility masks, all evaluation metrics, exact joint `(rot, seed, participant)` intersections, `10,000` paired participant bootstrap draws, and direction-correct W/T/L.
- **Job `15604773`** (`batch_gpu` A6000, `ExitCode 0:0`, `1201s`, `3.165 GiB` RSS, zero stderr): **`all_passed = True`**
- **Coverage:** **`20/20` configurations**, **`60,683` temporal evaluation sequences**, **7/7 regimes**, **both smoothers** (`ema`, `bm_surv`), **10/10 operating points**, **6/6 priority arms** (`H`, `H_conf`, `H_noTime`, `D`, `S2B1_F_surv`, `pf_const_alpha_fixed`).
- **Disclosed unverified coverage:** `S2B1_H_ecep` temporal replay is explicitly excluded from this verifier (`CMJ_PBS2D0R3VR_VERIFY_RECEIPT.json:disclosed_unverified_temporal_replay_arm`).
- **Maximum errors vs R3V:**
  - `max_metric_err = 0.00e+00`
  - `max_nll_err = 0.00e+00`
  - `max_simplex_err = 8.88e-16`
  - `max_d0_sync_err = 1.78e-15`
  - `max_boot_err = 0.00e+00`
  - `pf_const_alpha_mismatches = 0` (`20/20`)
  - `clean_errors = []`

## 2. Genuine Artifact-Copy Mutation Tests (`11/11` Rejected)
Replaces simulated counter mutations (`pbs2d0r3v_standalone_verify.py` lines 442–454). Every mutation modifies an actual copied artifact/input and reruns the real reconstruction/validation function:
| Mutation | Rejected | Intended Reason / Measured Effect |
|---|---|---|
| `checkpoint_weights` | True | `checkpoint_weight_metric_mismatch` (`delta_nll = 0.0118`) |
| `scaler_stats` | True | `scaler_metric_mismatch` (`delta_nll = 0.0475`) |
| `normalized_predictions` | True | `probability_simplex_violation:2.500e-01` |
| `arrival_indices` | True | `future_arrival_leakage:u_plus_dl_gt_t` |
| `fold_manifest` | True | `fold_participant_leakage:rot0` |
| `d0_output` | True | `d0_sync_posterior_mismatch:4.584e+00` |
| `temporal_params` | True | `temporal_selection_mismatch:mut7:H:sel_f1:[0.25]/-1.0!=[0.1]/-1.0` |
| `feasibility_mask` | True | `feasibility_mask_mismatch:mut8:H:op_5pct:True!=False` |
| `seed_identity` | True | `joint_intersection_or_seed_mismatch:ema:sel_f1:...:cfg:19!=20` |
| `metric_direction` | True | `wtl_direction_mismatch:ema:sel_f1:H_minus_S2B1_F_surv:nll:[5, 0, 12]!=[12, 0, 5]` |
| `bootstrap_ci` | True | `bootstrap_ci_mismatch:ema:sel_f1:H_minus_S2B1_F_surv:macro_f1_19:1.000e-02` |

## 3. Numerical Audit — `fixed4` Primary (`CMJ_PBS2D0R3VR_AUDIT_TABLES.{json,csv}`)
Full 7-regime tables are in `CMJ_PBS2D0R3VR_AUDIT_TABLES.json` and `.csv`. All contrasts below use `20/20` configs (`n=17`), participant-first aggregation, `10,000` paired bootstrap draws, and direction-correct W/T/L (`nll`, `FP/1k`, `pre_false_rate` lower-is-better).

### `H_conf − H`
| View | Δ Macro-F1 [95% CI] | Δ NLL [95% CI] (low↓) | Δ Seg50 [95% CI] | Δ FP/1k [95% CI] (low↓) | Δ BG→FG e03 | Δ FG→BG e03 |
|---|---:|---:|---:|---:|---:|---:|
| `raw` | `-0.0031 [-0.0079,+0.0024]` (6/0/11) | `-0.0063 [-0.0206,+0.0064]` (8/0/9) | `-0.0053 [-0.0090,-0.0019]` (5/0/12) | `+2.66 [+0.75,+4.46]` (5/0/12) | `-0.0244` (0/0/17) | `+0.0111` (11/0/6) |
| `ema:sel_f1` | `+0.0057 [+0.0021,+0.0100]` (12/0/5) | `-0.0137 [-0.0321,+0.0042]` (12/0/5) | `-0.0082 [-0.0180,+0.0015]` (7/0/10) | `+0.94 [-0.67,+2.50]` (5/0/12) | `-0.0054` (4/0/13) | `-0.0018` (6/0/11) |
| `bm:sel_f1` | `+0.0053 [+0.0018,+0.0093]` (11/0/6) | `-0.0134 [-0.0318,+0.0049]` (12/0/5) | `+0.0043 [-0.0022,+0.0117]` (9/0/8) | `+0.56 [-0.92,+2.07]` (8/0/9) | `-0.0060` (5/1/11) | `-0.0035` (7/0/10) |
| `ema:fp_b20` | `+0.0051 [+0.0010,+0.0092]` (12/0/5) | `+0.0136 [-0.0060,+0.0347]` (7/0/10) | `+0.0148 [+0.0020,+0.0291]` (11/0/6) | `-0.48 [-1.07,+0.03]` (9/0/8) | `+0.0107` (9/0/8) | `-0.0172` (5/0/12) |
| `bm:fp_b20` | `-0.0189 [-0.0332,-0.0056]` (7/0/10) | `+0.0104 [-0.0146,+0.0372]` (8/0/9) | `-0.0211 [-0.0315,-0.0104]` (4/0/13) | `+0.20 [-1.13,+1.54]` (8/1/8) | `-0.0172` (2/0/15) | `+0.0459` (12/0/5) |

### `H_conf − S2B1_F_surv`
| View | Δ Macro-F1 [95% CI] | Δ NLL [95% CI] (low↓) | Δ Seg50 [95% CI] | Δ FP/1k [95% CI] (low↓) | Δ BG→FG e03 | Δ FG→BG e03 |
|---|---:|---:|---:|---:|---:|---:|
| `raw` | `+0.0022 [-0.0026,+0.0068]` (12/0/5) | `-0.0042 [-0.0213,+0.0124]` (9/0/8) | `+0.0138 [+0.0096,+0.0190]` (17/0/0) | `-9.35 [-11.48,-7.30]` (17/0/0) | `-0.0010` (9/0/8) | `-0.0064` (5/0/12) |
| `ema:sel_f1` | `-0.0001 [-0.0059,+0.0069]` (8/0/9) | `+0.0233 [+0.0031,+0.0417]` (5/0/12) | `-0.0069 [-0.0203,+0.0063]` (9/0/8) | `-0.39 [-1.88,+1.15]` (9/0/8) | `+0.0067` (9/0/8) | `+0.0153` (13/1/3) |
| `bm:sel_f1` | `-0.0001 [-0.0055,+0.0064]` (8/0/9) | `+0.0187 [-0.0027,+0.0396]` (6/0/11) | `+0.0164 [+0.0076,+0.0261]` (14/0/3) | `-3.18 [-4.67,-1.72]` (15/0/2) | `-0.0038` (6/1/10) | `+0.0048` (11/0/6) |
| `ema:fp_b20` | `+0.0031 [-0.0044,+0.0113]` (9/0/8) | `+0.0249 [-0.0091,+0.0616]` (5/0/12) | `-0.0175 [-0.0436,+0.0076]` (9/0/8) | `+1.38 [-0.45,+3.50]` (8/0/9) | `+0.0304` (12/0/5) | `-0.0035` (9/0/8) |
| `bm:fp_b20` | `+0.0349 [+0.0146,+0.0561]` (10/0/7) | `-0.0277 [-0.0722,+0.0126]` (9/0/8) | `+0.0297 [+0.0092,+0.0532]` (13/0/4) | `-1.14 [-2.45,+0.11]` (8/0/9) | `+0.0261` (17/0/0) | `-0.0693` (0/0/17) |

### `H − S2B1_F_surv`
| View | Δ Macro-F1 [95% CI] | Δ NLL [95% CI] (low↓) | Δ Seg50 [95% CI] | Δ FP/1k [95% CI] (low↓) | Δ BG→FG e03 | Δ FG→BG e03 |
|---|---:|---:|---:|---:|---:|---:|
| `raw` | `+0.0053 [-0.0023,+0.0118]` (10/0/7) | `+0.0021 [-0.0180,+0.0235]` (8/0/9) | `+0.0191 [+0.0144,+0.0242]` (17/0/0) | `-12.00 [-14.06,-9.78]` (17/0/0) | `+0.0235` (17/0/0) | `-0.0175` (4/0/13) |
| `ema:sel_f1` | `-0.0058 [-0.0140,+0.0021]` (6/0/11) | `+0.0369 [+0.0170,+0.0579]` (5/0/12) | `+0.0012 [-0.0090,+0.0113]` (11/0/6) | `-1.33 [-2.73,+0.03]` (12/0/5) | `+0.0121` (14/1/2) | `+0.0171` (14/0/3) |
| `bm:sel_f1` | `-0.0054 [-0.0130,+0.0022]` (6/0/11) | `+0.0321 [+0.0136,+0.0520]` (3/0/14) | `+0.0121 [+0.0055,+0.0191]` (15/0/2) | `-3.74 [-5.84,-2.03]` (15/0/2) | `+0.0022` (11/0/6) | `+0.0083` (12/0/5) |
| `ema:fp_b20` | `-0.0021 [-0.0104,+0.0059]` (7/0/10) | `+0.0113 [-0.0206,+0.0431]` (7/0/10) | `-0.0323 [-0.0592,-0.0059]` (5/0/12) | `+1.85 [+0.03,+3.91]` (8/0/9) | `+0.0197` (12/1/4) | `+0.0136` (11/0/6) |
| `bm:fp_b20` | `+0.0538 [+0.0211,+0.0885]` (11/0/6) | `-0.0380 [-0.1051,+0.0251]` (8/0/9) | `+0.0507 [+0.0261,+0.0784]` (15/0/2) | `-1.34 [-2.73,-0.01]` (10/0/7) | `+0.0433` (17/0/0) | `-0.1152` (0/0/17) |

**Policy-fit budget matching vs realized evaluation matching:** Selecting under the identical `policy_fit` FP budget (`fp_b20`) does **not** yield matched evaluation operating points (e.g., `bm:fp_b20` shifts `BG→FG e03` by `+0.0261/+0.0433` and `FG→BG e03` by `-0.0693/-0.1152` with `17/0/0` and `0/0/17` W/T/L; `ema:fp_b20` shifts realized `FP/1k` by `+1.85` for `H − S2B1_F_surv`).

## 4. Resources & Governance
- **GPU:** `0.3336 / 5.0` GPU-h | **CPU:** `1.3344 / 60.0` core-h | **Max RSS:** `3.165 / 32.0 GiB`
- **Public:** `< 1.0 MiB / 10.0 MB` | **Private:** logs only (`< 0.1 MiB / 8.0 GiB`).
- No historical outputs modified; no new training, downloads, installs, or `sbj_0`/sealed access.
- **No discrepancies found** between independently reconstructed R3V outputs and saved R3V artifacts (`0.00e+00` across all `60,683` verified temporal sequences).
