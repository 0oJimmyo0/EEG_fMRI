# A4-1C — Real-Data Corrective Acquisition vs Transfer Experiment (VQA v2 `yes/no`)

- **Status:** `A4_1C_FEASIBLE_AND_FROZEN` / `A4_1C_RUN_COMPLETE` / `A4_1C_VERIFY_PASS`
- **Date:** 2026-12-31
- **Branch:** `codex/acmmm-audit` (starting HEAD `14daf656e950ab2a9b7f9f52260184f4f53146ec`)
- **Pre-outcome commits:** protocol/feasibility `6dfac7d`, Rosenbaum–Rubin caliper amendment `f40578a`, frozen subsets/schedules/trainer/verifier `e5860f9` (`private_subsets_and_schedules_sha256 = 8c1b3d2a03c69cee881577a6f6fa43a6efec89496d6a36949cc90188d04ce5d8`).
- **Scope:** `B40` split seed `42`, init seeds `[42, 1027, 3407, 67, 666]`, **`development` role UNOPENED/SEALED**. Zero val/test, GRID sealed access, downloads, extraction, or backbone training.

## 1. Candidate-Only Feasibility & Matching (`A4_1C_FEASIBILITY_TABLE.csv`)

- **Pre-outcome caliper diagnosis (preserved):** Uncalipered full bipartite matching (`859–914` pairs) failed `max|SMD| ≤ 0.10` (`0.62–0.70`) because the eligible `OVERRIDE` pool has substantially lower initial BCE than `REVERSE` (seed `42`: `1.636` vs `2.264`, raw `SMD = −0.799`), leaving an unmatchable high-BCE `REVERSE` tail. Applying the standard **Rosenbaum–Rubin Euclidean caliper `0.2 × √3 = 0.3464` pooled SD** candidate-only (prior to any probe or training access) achieved exact balance across ALL 5 seeds:

| Seed | `n_yn` | `MASTERED` | `COMPETITOR` | `elig_total` (`OV / RV`) | Caliper `matched_pool` | `max|SMD|` (3 draws) | Feasible `128` |
|---:|---:|---:|---:|---:|---:|---:|---|
| `42` | `4,502` | `1,625` | `15` | `2,387` (`1,491 / 896`) | `184` | `0.0924` | `True` |
| `1027` | `4,502` | `1,579` | `19` | `2,474` (`1,548 / 926`) | `201` | `0.0967` | `True` |
| `3407` | `4,502` | `1,598` | `30` | `2,366` (`1,498 / 868`) | `172` | `0.0960` | `True` |
| `67` | `4,502` | `1,594` | `20` | `2,404` (`1,530 / 874`) | `179` | `0.0935` | `True` |
| `666` | `4,502` | `1,581` | `16` | `2,433` (`1,501 / 932`) | `216` | `0.0986` | `True` |

## 2. Corrective Acquisition vs Probe Transfer (`u80` Primary, 5-Seed Mean; Draws Averaged Within Seed)

`85` runs (`REPLAY` & `Y-LOSS` × 1 draw; 5 stochastic arms × 3 draws; × 5 seeds) × `6` saved updates `[0, 10, 20, 40, 80, 160]` = **`510` checkpoints** (`102.93s` A6000, SLURM `15597103`, empty stderr). Full 510-row table: [A4_1C_RESULTS_ALL_510.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A4_1C_RESULTS_ALL_510.csv).

| Arm | `sel_pair_acc` | `sel_R` | `p_yn_acc` | `p_yn_gain` | `Δ vs REPLAY` | `p_yn_vqa` | `p_yn_bidir` | `p_yn_bce` | `mastered_ret` | `p_yn_rep_gain` | `p_yn_uns_gain` | `p_all_gain` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`REPLAY`** | — | — | **`0.3763`** | **`+0.0177`** | `0.0000` | **`0.7107`** | **`0.3811`** | `1.5986` | **`0.8768`** | **`+0.0219`** | `+0.0151` | **`+0.0127`** |
| **`Y-MATCH-O`** | **`0.9495`** | **`2.766`** | `0.3738` | `+0.0152` | `-0.0025` | `0.7087` | `0.3780` | `1.5959` | `0.8324` | `+0.0119` | **`+0.0173`** | `+0.0078` |
| `Y-OVERRIDE` | `0.9229` | `3.108` | `0.3690` | `+0.0104` | `-0.0073` | `0.7054` | `0.3728` | `1.6084` | `0.8300` | `+0.0090` | `+0.0113` | `+0.0077` |
| `Y-RANDOM` | `0.8854` | `2.567` | `0.3642` | `+0.0056` | `-0.0122` | `0.7042` | `0.3677` | `1.5955` | `0.8122` | `+0.0047` | `+0.0061` | `+0.0041` |
| **`Y-MATCH-R`** | `0.7604` | `1.842` | `0.3638` | `+0.0051` | `-0.0126` | `0.7032` | `0.3669` | `1.6049` | `0.8262` | `+0.0035` | `+0.0062` | `+0.0040` |
| `Y-REVERSE` | `0.7911` | `1.742` | `0.3612` | `+0.0026` | `-0.0151` | `0.7022` | `0.3647` | `1.5892` | `0.8039` | `-0.0024` | `+0.0057` | `+0.0016` |
| `Y-LOSS` | `0.7891` | `1.713` | `0.3562` | `-0.0025` | `-0.0202` | `0.7028` | `0.3600` | `1.6040` | **`0.7360`** | `-0.0183` | `+0.0074` | `-0.0010` |

### Key Descriptive Findings
- **Primary contrast (`Y-MATCH-O − Y-MATCH-R`, `u80` `yes/no` probe pair gain):** **`mean = +0.01005`** (`+1.00 pp`, range **`[-0.00029, +0.01987]`**, **`4 / 5` seeds positive**; per seed `[+0.00818, -0.00029, +0.01753, +0.00497, +0.01987]`).
- **Matched acquisition gap (`u80`):** `Y-MATCH-O` reaches **`0.9495`** (`R = +2.766`) vs `Y-MATCH-R` **`0.7604`** (`R = +1.842`, `+18.91 pp`). Unmatched arms follow the identical order (`Y-OVERRIDE > Y-RANDOM > Y-REVERSE > Y-LOSS`).
- **Crucial replay comparison:** Background-only **`REPLAY`** (at the lower `1e-4` LR, `128` bg/update) **outperforms every corrective arm** on overall `yes/no` probe pair gain (`+0.01770`, `mastered_ret = 0.8768`), leaving all corrective arms negative replay-adjusted (`-0.0025` to `-0.0202`). Notably, `Y-LOSS` hurts probe pair accuracy (`-0.0025`) with severe mastered-pair forgetting (`mastered_ret = 0.7360`).

## 3. Independent Verification (`A4_1C_VERIFY_RECEIPT.json`, `511.88s` CPU)

- Standalone zero-A4-production-import verifier (`a4_1c_verify.py`, `SHA 0c2b57d7...`).
- **ALL `510 / 510` checkpoints verified via pure-NumPy forward on the full probe cohort:** **`max_yn_pair_acc_err = 0.00e+00`**, **`max_all_pair_acc_err = 0.00e+00`**, `primary_contrast_recomp = +0.010049664...` (exact match).
- **Single-entrypoint `validate_bundle` mutations:** **`7 / 7` exact intended rejections** (`DEV_ROLE_OPENED`, `SCHEDULE_HASH_MISMATCH`, `SUBSET_SIZE_CORRUPTION`, `IMAGE_DISJOINTNESS_VIOLATION`, `WEIGHT_CORRUPTION`, `METRIC_MISMATCH`, `ALTERED_CONTRAST`).

## 4. Resources & Blockers

- **GPU:** `102.93s` (`0.03 / 5.0` A6000 GPU-h, SLURM `15597103`).
- **CPU:** `35.85s` feasibility + `511.88s` verify (`<0.2 / 40.0` core-h).
- **Additional private storage:** **`13 GiB / 20 GiB`** (`$ACMMM_DATA/paper_a-a4_1c`).
- **Blockers:** None.

**STOP after A4-1C.**
