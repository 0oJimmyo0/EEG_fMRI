# PB-S2D0-R3V Report — Verification Repair & Matched Operating-Point Audit

## Scope & Provenance
- **Start HEAD:** `ab9296257844abdcd815501d2b62aeadcdc93261` (`codex/acmmm-robust-fusion`)
- **Freeze HEAD (pre-scoring):** `007e414ea17d75b29bdaa667d4e021114c8fcff0`
- **Cohort:** WEAR `sbj_1..17` (`sbj_0` strictly sealed), 4 rotations, 5 seeds `[42, 1027, 3407, 67, 666]`, all 7 delay regimes.
- **Checkpoint provenance:**
  - `replay_saved_r3_ckpt`: `4/20` configs (`seed 42`, `pbs2d0r3/checkpoints/rot{0..3}_seed42_heads.pt`).
  - `regenerated_frozen_r3`: `16/20` configs (`seeds 1027/3407/67/666`, saved privately under `pbs2d0r3v/checkpoints/`).
- **Exact parity vs historical `pbs2d0r3/eval/*.json`:** `max_r3_f1_diff = 0.00e+00`, `max_r3_nll_diff = 0.00e+00` across all 20 configs, all 11 R3 arms, and all 7 delay regimes.

## 1. Independent Zero-Production-Import Verification (`CMJ_PBS2D0R3V_VERIFY_RECEIPT.json`)
- Job `15604579` (`batch_gpu` A6000, `00:00:33`, `ExitCode 0:0`): **`all_passed = True`**
- Executed **`20/20` checkpoints** (`4` replayed + `16` regenerated) and underlying FrozenIMU/SourceFusionHead/SurvivalGate checkpoints across all 4 rotations, all 17 eval participants, all 7 delay regimes, and all 7 priority arms (`4,165` sequence evaluations).
- Errors: `max_raw_f1_err = 0.00e+00`, `max_raw_nll_err = 2.21e-13`, `max_simplex_err = 8.88e-16`, `max_d0_err = 0.00e+00`, `boot_err = 0.00e+00`, `causality_violations = 0`, `feas_mismatch = 0`, `seed_pair_mismatch = 0`, `wtl_dir_mismatch = 0`.
- Mutations rejected: **`11/11`** (`checkpoint_weights`, `scaler_stats`, `normalized_predictions`, `arrival_causality`, `fold_leakage`, `d0_recovery`, `temporal_params`, `feasibility_mask`, `seed_pairing`, `metric_direction`, `bootstrap_ci`).

## 2. Additive PB-S2D0-R3 Errata (`CMJ_PBS2D0R3_ERRATA.json`)
Historical `pbs2d0r3/` artifacts are preserved untouched.
1. **`pf_const_alpha` `d=0` recovery fix:** enforcing `alpha = 1.0` at `d = 0` during `policy_fit` IID selection changed **`1/20`** configs (`rot=2, seed=42`: `1.0 -> 0.75`).
2. **W/T/L direction fix:** reversed **`28`** entries in R3 raw `fixed4` contrasts for lower-is-better metrics (`nll`, `false_changes_per_1k_stable`).
3. **Constrained temporal intersection fix (`fixed4 sel_early_constrained`):** exact joint `(rot, seed, participant)` intersection before seed averaging reduces coverage sharply:
   - **EMA:** `H−D: 2/20 (5/17)`, `H−H_asym: 0/20 (0/17)`, `H−H_in: 1/20 (4/17)`, `H−H_noTime: 3/20 (9/17)`, `H−S2B1_F_surv: 4/20 (9/17)`, `H−pf_const_alpha: 4/20 (9/17)`.
   - **BM (`bm_surv`):** `H−D: 6/20 (13/17)`, `H−H_asym: 0/20 (0/17)`, `H−H_in: 1/20 (4/17)`, `H−H_noTime: 8/20 (13/17)`, `H−S2B1_F_surv: 8/20 (13/17)`, `H−pf_const_alpha: 8/20 (13/17)`.

## 3. Matched Operating-Point Audit (`fixed4` Primary)
Full multi-regime tables are in `CMJ_PBS2D0R3V_RESULTS.json` and `CMJ_PBS2D0R3V_COMPARISON_TABLE.csv`.

### Feasibility on `policy_fit` IID (of 20 configs)
- **EMA `op_5pct`:** `H=2, D=2, H_noTime=1, H_conf=3, S2B1_F_surv=20, S2B1_H_ecep=4, pf_const_alpha_fixed=14`
- **EMA `op_10pct`:** `H=3, D=5, H_noTime=1, H_conf=7, S2B1_F_surv=20, S2B1_H_ecep=5, pf_const_alpha_fixed=16`
- **BM `op_5pct`:** `H=4, D=4, H_noTime=2, H_conf=4, S2B1_F_surv=20, S2B1_H_ecep=5, pf_const_alpha_fixed=17`
- **BM `op_10pct`:** `H=5, D=7, H_noTime=4, H_conf=7, S2B1_F_surv=20, S2B1_H_ecep=6, pf_const_alpha_fixed=19`
- **FP budgets `fp_b20..fp_b100`:** `20/20` (`n=17`) for all 7 arms on both EMA and BM (`fp_b10`: `20/20` except EMA `H_noTime=19/20`).

### Key Paired Contrasts: `H − S2B1_F_surv` (`fixed4`, direction-correct W/T/L)
| Smoother | Op-Point | Joint Cfg / P | Δ Macro-F1 [95% CI] | Δ NLL [95% CI] (low↓) | Δ Seg50 [95% CI] | Δ FP/1k [95% CI] (low↓) | Δ MeanE [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|
| EMA | `sel_f1` | 20 / 17 | `-0.0058 [-0.0140,+0.0021]` (6/0/11) | `+0.0369 [+0.0170,+0.0579]` (5/0/12) | `+0.0012 [-0.0090,+0.0113]` (11/0/6) | `-1.33 [-2.73,+0.03]` (12/0/5) | `+0.0146 [+0.0096,+0.0202]` (16/0/1) |
| EMA | `op_5pct` | 2 / 5 | `-0.0124 [-0.0268,+0.0008]` (1/0/4) | `+0.0605 [+0.0345,+0.0825]` (0/0/5) | `+0.0235 [+0.0079,+0.0425]` (5/0/0) | `-5.26 [-8.07,-2.45]` (5/0/0) | `+0.0129 [+0.0065,+0.0195]` (5/0/0) |
| EMA | `op_10pct` | 3 / 9 | `-0.0076 [-0.0174,-0.0001]` (3/0/6) | `+0.0425 [+0.0221,+0.0634]` (0/0/9) | `+0.0155 [+0.0012,+0.0295]` (8/0/1) | `-3.61 [-5.87,-1.62]` (9/0/0) | `+0.0131 [+0.0076,+0.0185]` (8/0/1) |
| EMA | `fp_b20` | 20 / 17 | `-0.0021 [-0.0104,+0.0059]` (7/0/10) | `+0.0113 [-0.0206,+0.0431]` (7/0/10) | `-0.0323 [-0.0592,-0.0059]` (5/0/12) | `+1.85 [+0.03,+3.91]` (8/0/9) | `+0.0166 [+0.0081,+0.0252]` (14/0/3) |
| EMA | `fp_b30` | 20 / 17 | `-0.0041 [-0.0120,+0.0039]` (7/0/10) | `+0.0228 [-0.0031,+0.0487]` (7/0/10) | `-0.0031 [-0.0191,+0.0132]` (8/0/9) | `-1.38 [-2.86,+0.04]` (11/0/6) | `+0.0091 [+0.0038,+0.0148]` (13/0/4) |
| EMA | `fp_b50` | 20 / 17 | `-0.0062 [-0.0145,+0.0018]` (6/0/11) | `+0.0384 [+0.0183,+0.0594]` (3/0/14) | `+0.0050 [-0.0121,+0.0201]` (11/0/6) | `-1.54 [-3.76,+0.64]` (10/0/7) | `+0.0120 [+0.0058,+0.0189]` (14/0/3) |
| BM | `sel_f1` | 20 / 17 | `-0.0054 [-0.0130,+0.0022]` (6/0/11) | `+0.0321 [+0.0136,+0.0520]` (3/0/14) | `+0.0121 [+0.0055,+0.0191]` (15/0/2) | `-3.74 [-5.84,-2.03]` (15/0/2) | `+0.0052 [-0.0001,+0.0105]` (11/0/6) |
| BM | `op_5pct` | 4 / 9 | `-0.0066 [-0.0165,+0.0006]` (2/0/7) | `+0.0545 [+0.0295,+0.0815]` (0/0/9) | `+0.0200 [+0.0088,+0.0339]` (9/0/0) | `-6.23 [-11.37,-2.29]` (8/0/1) | `-0.0069 [-0.0158,+0.0028]` (3/0/6) |
| BM | `op_10pct` | 5 / 9 | `-0.0083 [-0.0190,-0.0004]` (3/0/6) | `+0.0617 [+0.0327,+0.0919]` (0/0/9) | `+0.0092 [-0.0004,+0.0210]` (5/0/4) | `-3.72 [-6.41,-1.37]` (8/0/1) | `+0.0010 [-0.0099,+0.0122]` (3/0/6) |
| BM | `fp_b20` | 20 / 17 | `+0.0538 [+0.0211,+0.0885]` (11/0/6) | `-0.0380 [-0.1051,+0.0251]` (8/0/9) | `+0.0507 [+0.0261,+0.0784]` (15/0/2) | `-1.34 [-2.73,-0.01]` (10/0/7) | `-0.0360 [-0.0559,-0.0166]` (4/0/13) |
| BM | `fp_b30` | 20 / 17 | `-0.0052 [-0.0143,+0.0047]` (7/0/10) | `+0.0497 [+0.0275,+0.0721]` (3/0/14) | `+0.0009 [-0.0074,+0.0100]` (6/0/11) | `-0.67 [-1.41,+0.13]` (12/0/5) | `+0.0099 [+0.0033,+0.0155]` (14/0/3) |
| BM | `fp_b50` | 20 / 17 | `-0.0053 [-0.0130,+0.0023]` (6/0/11) | `+0.0320 [+0.0135,+0.0520]` (3/0/14) | `+0.0124 [+0.0058,+0.0194]` (15/0/2) | `-3.68 [-5.78,-2.00]` (15/0/2) | `+0.0063 [+0.0008,+0.0116]` (12/0/5) |

## 4. Numerical Findings & Limitations
- **Full-cohort support (`20/20`, `n=17`)**: On `sel_f1` and `fp_b30/fp_b50`, `H` does **not** beat `S2B1_F_surv` on `macro_f1_19` or `nll` (`nll` is consistently worse by `+0.023..+0.050`), while showing modest `mean_early03_acc` gains (`+0.005..+0.015`) alongside small `FG→BG pre_false_rate` increases (`+0.005..+0.007` on `sel_f1`/`fp_b50`). On `BM sel_f1` and `BM fp_b50`, `H` improves `seg_f1_50_nobg` (`+0.012`) and lowers `FP/1k` (`-3.7`).
- **Realized evaluation divergence**: Even when both arms select under the exact same `policy_fit` FP budget (`fp_b20`), realized evaluation `FP/1k` and directional `pre_false_rate` diverge materially (EMA `fp_b20`: `H` is `+1.85 FP/1k` and `-0.0323 Seg50`; BM `fp_b20`: `BG→FG pre_false_rate` `+0.0634`, `FG→BG pre_false_rate` `-0.0900`). Operating points are therefore **not** truly matched on evaluation.
- **Strict matched constraints (`op_5pct`, `op_10pct`)** have very low feasibility for learned heads (`1–7 / 20` configs), yielding incomplete participant support (`5–9 / 17`). Do not generalize from those subsets.
- **Scope boundary:** No research redesign, S2D1, new architecture, or sealed access performed.

## 5. Resources (`CMJ_PBS2D0R3V_RESOURCE_ACCOUNTING.json`)
- GPU: `0.7694` GPU-h (cap `15.0`) | CPU: `3.0778` core-h (cap `60.0`) | Max RSS: `9.673 GiB` (cap `32.0`)
- Private: `65.38 MiB` (cap `12.0 GiB`) | Public: `< 5.0 MiB` (cap `10.0 MB`)
- Preserved failed verifier runs: `15604494` (`00:00:03`), `15604537` (`00:00:03`).
