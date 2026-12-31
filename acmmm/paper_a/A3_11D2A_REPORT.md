# A3-11D2A — Independent Low-Rank Bilinear Learner (`BILL64`): Accessibility & Preference

- **Status:** `A3_11D1_R_ADDENDUM_VERIFIED` / `A3_11D2A_RUN_COMPLETE` / `A3_11D2A_VERIFY_PASS`
- **Classification:** **EXPLORATORY independent architecture** (`C0` confirmatory protocol and sealed evaluation speakers preserved untouched)
- **Date:** 2026-12-30
- **Branch / Pre-execution freeze:** `codex/acmmm-audit` / `502953b1f4339ec7667946078ea664d3f34888e6` (starting HEAD `8fca5816d9606c9420e30ae98de15c7b42195616`)
- **Scope:** Task 0 (`D1-R` addendum) + `BILL64` (`5` arms × `2` regimes × `2` targets × `2` directions × `5` seeds = **`200` runs × `8` steps = `1,600` checkpoints**). ZERO sealed access, downloads, extraction, or backbone training.

## 0. Task 0 — Bounded `D1-R` Verification Addendum (`A3_11D1_R_ADDENDUM_RECEIPT.json`)

Executed directly by committed [a3_11d1_r_addendum.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/a3_11d1_r_addendum.py) (`3.67s` CPU, zero production imports; original `A3_11D1_R_VERIFY_RECEIPT.json` preserved untouched):
- **Independent weight-to-`E` recomputation:** **`0.00e+00`** (replaced line 514 self-reference).
- **Localized fit tie flips:** `3` entries across `2` `u20` checkpoints (`CMD4__k20_a2...s1027 u20`: `idx=3472, s_np=-7.45e-9, s_pt_cpu=+1.19e-7`; `GLOBAL8__k600...s42 u20`: nearest-zero `idx=1677, s_np=-2.09e-7, s_pt_cpu=-2.12e-7`, crossed `0` on GPU PyTorch).
- **Reused controls bound:** `800` `C2C` rows + `960` `D0` rows; `schedule_c1_prefix_mismatches_all_5_seeds = 0`; **`max_remaining_summary_fields_err = 0.00e+00`**.

## 1. `BILL64` Implementation Checks

- `za = Linear(128,64,bias=False)(audio)`, `zv = Linear(768,64,bias=False)(video)`, `logit = (za * zv).sum(-1) / sqrt(64) + scalar_bias` (init `0`), `BCEWithLogitsLoss`, **`57,345`** trainable parameters.
- Inverse-transform function equivalence numerically verified (`max_err = 2.57e-5`); matched initial weights across all arms per seed (SHA-256 asserted).

## 2. `BILL64` Feasibility Table (`A3_11D2A_FEASIBILITY_TABLE.csv`)

| Arm | `P_u480` | `P_q0 / P_q1` | `α=0 bg u480` (`cmd / col`) | `bal u80 AUC` (`cmd / col`) | `bal u480 AUC` (`cmd / col`) | `ΔAUC u80` (`cmd / col`) | Feasible (`u480`)? |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **`BASE`** | **`-0.4997`** | `-0.5569 / -0.4424` | `0.8740 / 0.8771` | `0.8403 / 0.9244` | `0.8077 / 0.9251` | `0.0000 / 0.0000` | `False` |
| **`CMD4`** | `-0.3448` | `-0.3944 / -0.2951` | `0.8764 / 0.8819` | `0.8509 / 0.9117` | `0.8202 / 0.9207` | `+0.0106 / -0.0127` | `False` |
| **`CMD8`** | `-0.3149` | `-0.3597 / -0.2701` | `0.8740 / 0.8799` | `0.8262 / 0.8671` | `0.8382 / 0.9167` | `-0.0141 / -0.0573` | `False` |
| **`CMD8_NORM`** | `-0.3069` | `-0.3319 / -0.2819` | **`0.8917 / 0.8920`** | **`0.8809 / 0.8844`** | **`0.8695 / 0.9267`** | **`+0.0407 / -0.0399`** | `False` |
| **`GLOBAL8`** | `-0.4830` | `-0.5139 / -0.4521` | `0.8427 / 0.8382` | `0.7577 / 0.9043` | `0.7772 / 0.9102` | `-0.0826 / -0.0201` | `False` |

## 3. Preference Trajectories (`P = cmd_dist_acc − col_dist_acc`, `α=0`) & Comparison vs `FUSE2`

| Arm | `u20` | `u40` | `u80` | `u120` | `u160` | `u240` | `u320` | `u480` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BASE` | `-0.5003` | `-0.5115` | `-0.5135` | `-0.5080` | `-0.5073` | `-0.5035` | `-0.5038` | `-0.4997` |
| `CMD4` | `-0.0785` | `-0.2240` | `-0.2858` | `-0.3003` | `-0.3139` | `-0.3309` | `-0.3312` | `-0.3448` |
| **`CMD8`** | **`+0.1660`** | **`+0.0333`** | `-0.1111` | `-0.1757` | `-0.2181` | `-0.2538` | `-0.2806` | **`-0.3149`** |
| **`CMD8_NORM`** | **`+0.2653`** | **`+0.2094`** | **`+0.0528`** | `-0.0670` | `-0.1497` | `-0.2198` | `-0.2688` | **`-0.3069`** |
| `GLOBAL8` | `-0.4663` | `-0.4708` | `-0.4747` | `-0.4757` | `-0.4753` | `-0.4785` | `-0.4806` | `-0.4830` |

**Key descriptive comparison vs `FUSE2` (negative preserved):**
1. The baseline **`col_mismatch` inductive preference replicates** across architectures (`BILL64 BASE: P_u480 = -0.4997` vs `FUSE2 BASE: -0.7635`), as does balanced accessibility (`BILL64 BASE u80 AUC = 0.8403 / 0.9244`).
2. Unlike `FUSE2` (where `CMD8` permanently locks in `P_u480 = +0.3875`), in **`BILL64`**, `CMD8` and `CMD8_NORM` flip preference **early** (`u20: +0.1660 / +0.2653`, `u40: +0.0333 / +0.2094`, `u80 CMD8_NORM: +0.0528`) and then **drift back** to `col_mismatch` by `u480` (`-0.3149 / -0.3069`, still `+0.18–+0.19` above `BASE`). **`0 / 5` `BILL64` arms pass `u480` feasibility.**
3. This is consistent with `BILL64`'s exact linear preconditioning equivalence (`inv_err = 2.57e-5`): subspace gain alters the early gradient trajectory without trapping the optimization in a permanently flipped nonlinear basin.

## 4. Standalone Independent Verification (`a3_11d2a_verify.py`, `63.4s` CPU)

- Zero production imports; receipt generated directly by committed script (`A3_11D2A_VERIFY_RECEIPT.json`).
- **ALL `1,600 / 1,600` checkpoints pure-NumPy verified:** `0` nonfinite params, `max_raw_dev_logit_err = 3.81e-5`, **`max_saved_logit_metric_err = 0.0`**, **`max_np_dev_acc_err = 0.0`**, **`max_pref_err = 0.0`**, `max_np_dev_auroc_err = 1.45e-4` (`4` tie-swaps).
- Single-entrypoint `validate_bundle`: clean pass + **`8 / 8` exact non-self-copy genuine corruption rejections** (`DEV_LEAKAGE`, `PARAM_COUNT_OR_ARCH`, `WEIGHT_CORRUPTION`, `CONDITION_SWAP`, `WRONG_DIRECTION`, `FINITE_LOGIT_CORRUPTION`, `LABEL_OR_METRIC_CORRUPTION`, `ALTERED_PREFERENCE_METRIC`).

## 5. Resources & Artifacts

- **GPU:** SLURM `15592876` (`1× RTX A6000`, `220.3s` train, `6.46s` score, `~0.068 / 3.0` GPU-h).
- **CPU:** `3.67s` D1-R addendum + `63.4s` D2A verify (`<0.05 / 30.0` core-h).
- **Private storage:** `602 MiB / 6.0 GiB` (`$ACMMM_DATA/paper_a-a3_11d2a`).
- **Downloads / extraction / sealed access:** `0`.
- **Public artifacts:** `A3_11D2A_{FROZEN_PROTOCOL.json,REPORT.md,FEASIBILITY_TABLE.csv,PREF_TRAJ.csv,TRAJ_ALL_200.csv}`, `a3_11d1_r_addendum.py`, `a3_11d2a_{run,verify}.py`, `a3_11d2a_run.sbatch`, `receipts/A3_11D1_R_ADDENDUM_RECEIPT.json`, `receipts/A3_11D2A_{RUN,VERIFY}_RECEIPT.json`.

**STOP after A3-11D2A. No D2B.**
