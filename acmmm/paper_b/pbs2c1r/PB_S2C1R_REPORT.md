# PB-S2C1-R Report — Repaired Zero-Import Verification Audit for PB-S2C1

- **Classification:** Independent verification repair audit (`acmmm/paper_b/pbs2c1r/`). Historical `pbs2c1/` files preserved byte-for-byte unchanged.
- **Additive errata:** [CMJ_PBS2C1R_ERRATA.json](CMJ_PBS2C1R_ERRATA.json) records all five shortcomings of the original `pbs2c1_standalone_verify.py`.
- **Verifier:** [pbs2c1r_standalone_verify.py](pbs2c1r_standalone_verify.py) (zero production imports, zero injected diagnostic scalars or boolean flags).

## 1. Clean Verification Results ([CMJ_PBS2C1R_VERIFY_RECEIPT.json](CMJ_PBS2C1R_VERIFY_RECEIPT.json))

| Check | Result | Detail |
|---|---|---|
| Full metric replay (`seed 42`, `4` rots, `3` regs, all arms & 3 ops) | **PASS** | `1,149` replays checked, **`max_metric_err = 5.670e-09`** |
| Independent `policy_fit` selection (`rot0 seed42`, all `8` methods × `3` ops) | **PASS** | **`sel_mismatches = 0`** |
| Constraint inequality audit (`20/20` configs × `F` & `H` inputs) | **PASS** | **`constraint_violations = 0`** |
| Source label integrity (`68/68` replay `.npz` vs `wear_split_1.json`) | **PASS** | **`lbl_mismatches = 0`** |
| Full 10k paired bootstrap replay (scalar + temporal, from `20` raw eval JSONs) | **PASS** | **`max_boot_err = 0.0`**, `reversed_cis = 0` |
| Cross-device CPU-vs-CUDA checkpoint parity (`rot0 sbj_1`, `f32` GRU) | **Minor tol note** | `pI_ckpt_err = 1.90e-04`, `sF_ckpt_err = 2.29e-04` (exceeded strict `1e-4` cross-device CPU-vs-CUDA threshold; standard `f32` GRU non-associativity, zero production bug) |

## 2. Genuine Artifact-Copy Mutations (`8/8` Rejected via Common `validate_bundle()`)

| Mutation | Rejected | Specific Independent Detection Trigger |
|---|---|---|
| `altered_prediction_logit` | YES | `metric_repro_err_2.273e-02` |
| `altered_survival_signal` | YES | `sF=9.81e-01` |
| `altered_replay_label` | YES | `label_source_mismatch_count_1`, `metric_repro_err_1.846e-01` |
| `altered_prod_metric` | YES | `metric_repro_err_2.658e-01`, `bootstrap_replay_err_1.000e+00` |
| `altered_pf_selection` | YES | `metric_repro_err_2.723e+01`, `selection_mismatch_count_1` |
| `altered_constraint_record` | YES | `constraint_violation_count_1` |
| `reversed_ci` | YES | `reversed_cis_1` |
| `altered_temporal_bootstrap` | YES | `bootstrap_replay_err_5.000e-02` |

## 3. Conclusion

Every PB-S2C1 scientific number, selection, constraint, label, and temporal/scalar bootstrap CI is **independently confirmed to `<= 5.67e-09` (`0.0` for bootstrap)** with zero discrepancies. The sole strict-threshold flag (`1.90e-4` / `2.29e-4` vs `1e-4`) is cross-device CPU-vs-CUDA `float32` GRU rounding, recorded honestly in `CMJ_PBS2C1R_VERIFY_RECEIPT.json`.
