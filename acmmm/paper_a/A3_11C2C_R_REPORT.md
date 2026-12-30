# A3-11C2C-R — Complete Independent Verification of A3-11C2C

- **Status:** `A3_11C2C_R_COMPLETE_VERIFIED`
- **Date:** 2026-12-30
- **Branch / Pre-execution freeze:** `codex/acmmm-audit` / `a56ff1ded7fcda4096e81443f07b2c650c35c1f2` (starting HEAD `1de63b69054eb83da7645622999980b59b4f0910`)
- **Scope:** CPU-only complete independent zero-production-import verification of ALL `1,760` existing `A3-11C2C` checkpoints, raw authorized alignments, independently fitted `B600` preprocessing, schedules, raw logits, all CSV rows, all `48` contrasts, and `11` genuine corruption tests. **ZERO training, GPU, downloads, extraction, or sealed evaluation access.**

## 1. Complete Reconstruction Results (Task 1)

| Check | Result | Tolerance |
|---|---|---|
| Raw alignments (`alignments.zip` vs manifest) | **`9,744 / 9,744`, `0` mismatches** | exact |
| Independent `B600` preprocessing (`a_mu, a_sd, v_mu, v_sd, pca_vt128`) | `0.0, 0.0, 0.0, 0.0, 7.37e-14` | `≤ 1e-12` |
| `C1` `[:80]` schedule prefix parity (5 seeds × bg + 5 dist levels) | **`0` mismatches** | exact |
| `k20_a0/a1/a2` pairwise disjoint, `⊂ B200`, `E`-disjoint (`400` blks) | **PASS** | exact |
| Shared `k200`/`k600` reused once (40 runs each, no duplication) | **PASS** | exact |
| Checkpoints verified with pure-NumPy `FUSE2` forward | **`1,760 / 1,760`**, `0` nonfinite params | exact |
| Max raw dev logit error (pure NumPy vs saved PyTorch logits) | **`1.29e-5`** | `≤ 5e-5` |
| Max dev metric error (`bg/dist acc, auroc, comp_agree, s13/s18/s28`) | **`0.0`** | `≤ 1e-12` |
| Max saved-logit continuous error (`dev_dist_nll`, `dev_dist_u`) | **`< 1e-12`** | `≤ 1e-12` |
| Max NumPy-forward continuous error (`dev_dist_nll`, `dev_dist_u`) | **`4.51e-7`** | `≤ 5e-5` |
| Max contrast CSV error (all `48` rows) | **`0.0`** | `≤ 1e-12` |
| Fit-side near-zero-tie sign flips (NumPy `float64 erf` vs PyTorch `float32`) | **`1` single row** (`2` CSV cols: `fit_unsel`, `fit_common_b600`) | disclosed |

**Pinpointed razor-edge tie flip:** `k20_a2__a0.5__col_mismatch__q0_bg_q1_dist__s67 u120` (`fit_unsel`: `1 / 9,280 = 1.078e-4`; `s_np = +5.96e-7` vs `s_pt = -1.13e-6`). Zero dev sign disagreements across all `1,760` checkpoints.

## 2. `k200(α=0.10) − k20(α=0.50)` Command Transfer & Reversal (Task 2)

Full breakdowns by speaker (`s13/s18/s28`), assignment (`a0/a1/a2`), direction (`q0_bg_q1_dist`, `q1_bg_q0_dist`), and seed (`42,1027,3407,67,666`) are saved in [A3_11C2C_R_K200_VS_K20_TRAJ.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A3_11C2C_R_K200_VS_K20_TRAJ.csv). Per-target coverage, weighting, and common-`E` differences are saved in [A3_11C2C_R_WEIGHT_AND_COVERAGE.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A3_11C2C_R_WEIGHT_AND_COVERAGE.csv).

| Step | `k200(α=0.10)` | `k20(α=0.50)` Mean | Diff (`k200 − k20`) |
|---:|---:|---:|---:|
| `u20` | `0.2177` | `0.5588` | `-0.3411` |
| `u40` | `0.1434` | `0.5422` | `-0.3988` |
| `u80` | `0.1903` | `0.4506` | `-0.2603` |
| `u120` | `0.3049` | `0.4123` | `-0.1074` |
| **`u160`** | **`0.4326`** | **`0.3936`** | **`+0.0390`** |
| `u240` | `0.5510` | `0.3813` | `+0.1698` |
| `u320` | `0.5729` | `0.3740` | `+0.1990` |
| `u480` | `0.5847` | `0.3709` | `+0.2138` |

**Observed reversal interval:** **`(u120, u160]`** (stays strictly positive at `u160, u240, u320, u480`).

## 3. Single-Entrypoint Genuine Corruption Tests (Task 3)

`validate_bundle(bundle)` (zero production imports) passed the clean actual bundle (`fwd_diff=3.81e-6`, `n_rows=1760`, `contrast_err=0.0`) and rejected **`11 / 11`** genuinely corrupted copies with exact intended reason codes:
`SCHEDULE_SUBSTITUTION`, `VALID_BINARY_LABEL_FLIP`, `FINITE_PARAM_CHANGE`, `NON_SIGN_CHANGING_LOGIT_CORRUPTION`, `ROW_MAPPING_ERROR`, `CONDITION_SWAP`, `ASSIGNMENT_SWAP`, `E_CONTAMINATION`, `ALTERED_SPEAKER_METRIC`, `ALTERED_DERIVED_METRIC`, `WRONG_DIRECTION`.

## 4. Resources & Artifacts

- **CPU:** `301.2s` pure-NumPy forward across all `1,760` checkpoints + minor checks (`<0.5 / 40.0` CPU core-h).
- **GPU / Downloads / Additional Private Storage / Sealed Access:** `0`.
- **Public artifacts:** `A3_11C2C_R_FROZEN_RULES.json`, `A3_11C2C_R_REPORT.md`, `A3_11C2C_R_K200_VS_K20_TRAJ.csv`, `A3_11C2C_R_WEIGHT_AND_COVERAGE.csv`, `a3_11c2c_r_verify.py`, `receipts/A3_11C2C_R_VERIFY_RECEIPT.json`.

**STOP after A3-11C2C-R.**
