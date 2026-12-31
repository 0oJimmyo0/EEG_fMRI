# A3-11D1-R — Verification Provenance Repair & Evidence Consolidation

- **Status:** `A3_11D1_R_COMPLETE_VERIFIED`
- **Date:** 2026-12-30
- **Branch / Pre-execution freeze:** `codex/acmmm-audit` / `ba8bdbf0b114ecdad7a671d8e030869c1b8bab25` (starting HEAD `8f0d835faba0556f880bd275e1aa89af091238de`)
- **Script / Receipt:** [a3_11d1_r_verify.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/a3_11d1_r_verify.py) (`SHA 4a04ef66...`) → [A3_11D1_R_VERIFY_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A3_11D1_R_VERIFY_RECEIPT.json) (generated directly with zero inline scripts, zero production imports, CPU-only).
- **Historical preservation:** Original `A3_11D1_VERIFY_RECEIPT.json` and `a3_11d1_verify.py` preserved untouched.

## 1. Provenance Discrepancy Diagnosis (Task 1)

Confirmed exact root cause of the `A3-11D1` receipt provenance mismatch:
- In committed `a3_11d1_verify.py`, `dev_dist_auroc` was grouped into `max_dev_acc_err <= 1e-12`, which tripped on `1 / 6,912 = 1.4468e-4` during the full `3,840`-ckpt run (`510.5s`).
- Rather than editing and re-running `a3_11d1_verify.py`, `A3_11D1_VERIFY_RECEIPT.json` was written by an inline Python heredoc (`task-1270`) that verified saved-logit metrics (`0.0`), 40 summary rows (`0.0`), and `8/8` mutations while transcribing the prior `510.5s` run's `3.53e-5` / `1.4468e-4` numbers.
- **Repair:** `a3_11d1_r_verify.py` executes the entire pipeline end-to-end from committed code in a single deterministic pass (`630.9s` CPU) with separated tolerances, exact rank-swap localization, SHA-256 input/script hashes, and `12/12` non-self-copy mutation tests.

## 2. Complete Independent Verification Results (Task 2)

| Check | Result | Tolerance |
|---|---|---|
| Independent `B600` subspaces (`a_cmd`, `v_cmd` projector max err) | `2.67e-13`, `0.0` | `≤ 1e-12` |
| Fit-only energy scalars (`c_a_err`, `c_v_err`) | `4.44e-16`, `4.71e-14` | `≤ 1e-12` |
| Checkpoints verified via pure-NumPy `FUSE2` forward | **`3,840 / 3,840`**, `0` nonfinite | exact |
| Max raw dev logit error (pure NumPy vs saved PyTorch logits) | **`3.53e-5`** | `≤ 1e-4` |
| Max saved-logit metric error (all `3,840` rows × bg/dist/full/spk) | **`0.0`** | `≤ 1e-12` |
| Max pure-NumPy dev accuracy error (separated from AUROC!) | **`0.0`** | `≤ 1e-12` |
| Max pure-NumPy dev continuous error (`nll`, `u`) | **`3.51e-7`** | `≤ 1e-4` |
| Max pure-NumPy dev AUROC error | `1.45e-4` (**`3` localized tie-swaps**) | documented |
| Max summary error (ALL **`40`** rows, all numeric + boolean fields) | **`0.0`**, `0` bool mismatches | `≤ 1e-12` |

### Exact Localized AUROC Rank Swaps (`3 / 3,840` checkpoints, all `|gap| ≤ 1.55e-6`)
1. `CMD4__k20_a0__a0.1__col_mismatch__q1_bg_q0_dist__s42 u80` (`s28`, pos `265` / neg `274`): `gap_np = +9.54e-7`, `gap_sv = -4.77e-7` (`auc_err = 1.4468e-4`).
2. `CMD4__k20_a1__a0.1__col_mismatch__q1_bg_q0_dist__s666 u80` (`s28`, pos `238` / neg `198`): `gap_np = -1.55e-6`, `gap_sv = +8.34e-7` (`auc_err = 1.4468e-4`).
3. `CMD4__k600__a0.1__col_mismatch__q0_bg_q1_dist__s67 u20` (`s13`, pos `66` / neg `60`): `gap_np = 0.0`, `gap_sv = +5.96e-8` (`auc_err = 7.2338e-5`).

### Fit-Side Near-Zero Tie Flips (`3` CSV entries across `2` checkpoints)
- `CMD4__k20_a2__a0.1__col_mismatch__q0_bg_q1_dist__s1027 u20`: `fit_common_b600_acc` (`1/9600 = 1.0417e-4`), `fit_unsel_acc` (`1/9280 = 1.0776e-4`).
- `GLOBAL8__k600__a0.5__cmd_mismatch__q0_bg_q1_dist__s42 u20`: `fit_bg_acc` (`1/9600 = 1.0417e-4`).

## 3. Genuine Non-Self-Copy Mutation Tests (Task 3)

Single entrypoint `validate_bundle(bundle)` passed the clean real bundle (`D_re=-0.118056, c_a_re=2.498929, np_logit_err=1.07e-5`) and rejected **`12 / 12`** genuinely corrupted real artifact copies with exact intended reason codes:
`DEV_LEAKAGE_IN_BASIS`, `ENERGY_SCALAR_CORRUPTION`, `WRONG_BASIS_OR_GAIN`, `HIDDEN_NORMALIZATION`, `SCHEDULE_SUBSTITUTION`, `ASSIGNMENT_REUSE_ERROR`, `WRONG_DIRECTION`, `WEIGHT_CORRUPTION`, `FINITE_LOGIT_CORRUPTION`, `E_METRIC_CORRUPTION`, `REUSED_CONTROL_CORRUPTION`, `ALTERED_SUMMARY_OR_REVERSAL`.

## 4. `POST_FREEZE` Supplementary Descriptive Tables (Task 4)

- **Geometry contrasts (`u480`, [A3_11D1_R_SUPP_GEOMETRY_CONTRASTS.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A3_11D1_R_SUPP_GEOMETRY_CONTRASTS.csv)):**
  - `P`: `low (CMD8_NORM − BASE) = +1.0069`, `high (CMD8 − GLOBAL8) = +1.1476`, `interaction = +0.1406`.
  - `D`: `low (CMD8_NORM − BASE) = -0.6354`, `high (CMD8 − GLOBAL8) = -0.7203`, `interaction = -0.0848`.
- **Breakdowns:** [A3_11D1_R_SUPP_BREAKDOWN_U480.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A3_11D1_R_SUPP_BREAKDOWN_U480.csv) (per speaker, direction, seed, `k20` assignment).
- **8-step metric trajectories:** [A3_11D1_R_SUPP_METRICS_TRAJ.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A3_11D1_R_SUPP_METRICS_TRAJ.csv) (`acc`, `auroc`, `raw U` coverage gains by target).

## 5. Resources & Artifacts

- **CPU:** `630.9s` (`~0.18 / 20.0` core-h). **GPU / Downloads / Additional private storage / Sealed access:** `0`.
- **Public artifacts:** `A3_11D1_R_{FROZEN_RULES.json,REPORT.md,SUPP_GEOMETRY_CONTRASTS.csv,SUPP_BREAKDOWN_U480.csv,SUPP_METRICS_TRAJ.csv}`, `a3_11d1_r_verify.py`, `receipts/A3_11D1_R_VERIFY_RECEIPT.json`.

**STOP after A3-11D1-R.**
