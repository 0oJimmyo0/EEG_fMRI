# A4-1D — Corrective Learning Revisions R1–R4 on Real VQA v2 (`yes/no`)

- **Status:** `A4_1D_AGGREGATE_COMPLETE` / `A4_1D_VERIFY_PASS`
- **Date:** 2026-12-31
- **Branch:** `codex/acmmm-audit` (starting HEAD `1d266b0ff6129d6889c0d347e326ebf22842f996`)
- **Pre-outcome freeze commit:** `f633286aeb9a1356a49e6678a464f06c955b14c3` (protocol, method tracker, sharded trainer & standalone zero-import verifier pushed before any training/outcomes).
- **Scope:** `B40` split seed `42`, init seeds `[42, 1027, 3407, 67, 666]`, **`development` role UNOPENED/SEALED**. Reused exact A4-1C subsets/schedules (`SHA 8c1b3d2a03c69cee881577a6f6fa43a6efec89496d6a36949cc90188d04ce5d8`, 50 instances, `max|SMD| = 0.098552`, image-disjoint). Zero val/test, GRID sealed access, downloads, extraction, synthetic experiments, or backbone training.

## 1. Design & Actual Exposure

- **Revisions active:** **R1** (`alpha in [0.02, 0.10, 0.50]`), **R2** (`BG128` vs reused `BG64`), **R3** (`ENDPOINT` softplus margin), **R4** (`RELATION` softplus margin). R5–R9 remain inactive per [A4_METHOD_TRACKER.md](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A4_METHOD_TRACKER.md).
- **Runs:** `450` new `BG128` corrective runs (`50` instances × `3` objectives × `3` alphas) + `5` new `REPLAY64` controls + reused A4-1C `REPLAY128` (`5` runs) and `BG64/FULL/0.50` (`50` runs) = **`510` runs / `3,060` checkpoint rows** (`[0, 10, 20, 40, 80, 160]`, primary `u80`).
- **Actual endpoint exposure at `u80`:** `REPLAY64` = `5,120` bg / `0` corr; `REPLAY128` = `10,240` bg / `0` corr; `BG64` corrective = `5,120` bg / `2,560` corr pairs (`10,240` total); `BG128` corrective = `10,240` bg / `2,560` corr pairs (`15,360` total).
- Full tables: [A4_1D_RESULTS_ALL_3060.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A4_1D_RESULTS_ALL_3060.csv), [A4_1D_U80_SUMMARY.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A4_1D_U80_SUMMARY.csv), [A4_1D_CONTRASTS.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A4_1D_CONTRASTS.csv), [A4_1D_DIAGNOSTICS_ALL.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A4_1D_DIAGNOSTICS_ALL.csv).

## 2. Replay Controls & Top Cells vs `REPLAY128` (`u80`, 5-Seed Mean; Draws Averaged Within Seed)

| Arm | BG | Obj | `α` | `sel_acc` | `p_yn_acc` | `p_yn_gain` | `Δ vs R128` | `pos/5` | `ret` | `repR` | `+g/-l` | `exA/exR` | `repQ` | `unsQ` | `all_g` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`REPLAY128`** | BG128 | NONE | `0.00` | — | `0.3763` | **`+0.01770`** | `0.00000` | — | `0.8768` | `0.0964` | `70.6/50.4` | `0.0/0.0` | `+0.0219` | `+0.0151` | `+0.0127` |
| `REPLAY64` | BG64 | NONE | `0.00` | — | `0.3718` | `+0.01315` | `-0.00456` | — | `0.8849` | `0.0846` | `62.0/47.0` | — | — | — | `+0.0088` |
| **`Y-MATCH-R`** | BG128 | FULL | `0.02` | `0.020` | `0.3783` | **`+0.01963`** | **`+0.00193`** | **`5/5`** | `0.8763` | `0.0996` | `73.0/50.6` | `4.4/2.0` | `+0.0212` | `+0.0187` | `+0.0138` |
| `Y-MATCH-R` | BG128 | RELATION | `0.02` | `0.026` | `0.3772` | `+0.01858` | `+0.00088` | `3/5` | `0.8769` | `0.0976` | `71.5/50.3` | `3.1/2.2` | `+0.0204` | `+0.0174` | `+0.0133` |
| `Y-MATCH-O` | BG128 | ENDPOINT | `0.02` | `0.294` | `0.3770` | `+0.01835` | `+0.00064` | `2/5` | `0.8748` | `0.0986` | `72.2/51.3` | `5.5/3.9` | `+0.0230` | `+0.0155` | `+0.0131` |
| `Y-MATCH-O` | BG128 | FULL | `0.10` | `0.679` | `0.3767` | `+0.01805` | `+0.00035` | `2/5` | `0.8673` | `0.1023` | `74.9/54.3` | `14.1/9.8` | `+0.0213` | `+0.0160` | `+0.0122` |
| `Y-MATCH-R` | BG128 | ENDPOINT | `0.02` | `0.032` | `0.3765` | `+0.01788` | `+0.00018` | `2/5` | `0.8745` | `0.0980` | `71.8/51.4` | `5.3/4.1` | `+0.0210` | `+0.0159` | `+0.0128` |
| `Y-RANDOM` | BG128 | FULL | `0.02` | `0.144` | `0.3764` | `+0.01776` | `+0.00006` | `3/5` | `0.8756` | `0.0971` | `71.1/50.9` | `4.6/4.1` | `+0.0222` | `+0.0150` | `+0.0126` |
| `Y-MATCH-O` | BG128 | FULL | `0.02` | `0.266` | `0.3763` | `+0.01770` | `+0.00000` | `2/5` | `0.8732` | `0.0985` | `72.1/51.9` | `4.2/2.7` | `+0.0216` | `+0.0153` | `+0.0127` |
| `Y-MATCH-O` | BG128 | RELATION | `0.50` | `0.803` | `0.3754` | `+0.01677` | `-0.00093` | `3/5` | `0.8615` | `0.1034` | `75.7/56.6` | `26.4/21.3` | `+0.0102` | `+0.0209` | `+0.0119` |
| `Y-MATCH-O` | BG128 | ENDPOINT | `0.50` | `0.999` | `0.3751` | `+0.01648` | `-0.00123` | `3/5` | `0.8517` | `0.1087` | `79.5/60.7` | `32.7/23.8` | `+0.0158` | `+0.0169` | `+0.0106` |
| `Y-MATCH-O` | BG128 | FULL | `0.50` | `0.956` | `0.3741` | `+0.01548` | `-0.00222` | — | `0.8284` | `0.1202` | `87.9/70.3` | `41.3/23.9` | `+0.0119` | `+0.0177` | `+0.0088` |
| `Y-MATCH-O` | BG64 | FULL | `0.50` | `0.949` | `0.3738` | `+0.01519` | `-0.00251` | — | `0.8324` | `0.1175` | `86.0/68.7` | `40.0/24.6` | `+0.0119` | `+0.0173` | `+0.0078` |

- **`7 / 40` corrective cells** exceed `REPLAY128` on mean `p_yn_pair_gain` at `u80` (`+0.00000` to `+0.00193`); only `Y-MATCH-R / BG128 / FULL / a=0.02` is positive in **`5/5` seeds** (`[+0.0058, +0.0009, +0.0003, +0.0018, +0.0009]`, `sd = 0.00225`), **but with `sel_acc = 0.020`** (minimal corrective acquisition).
- **`REPLAY128 − REPLAY64`:** `+0.00456` (`sd = 0.00569`, `3/5` seeds positive, `[-0.0009, +0.0061, -0.0018, +0.0079, +0.0114]`).

## 3. Factor Effects & Matched `O − R` Contrasts (`u80`)

- **R2 (`BG128 − BG64` at `FULL / a=0.50`):** `Y-LOSS +0.00298` (`4/5`), `Y-RANDOM +0.00023` (`2/5`), `Y-MATCH-O +0.00029` (`1/5`), `Y-MATCH-R -0.00257` (`1/5`). Mastered retention Δ: `-0.00002` to `-0.00896` (no consistent retention gain from doubling bg batch alone at `a=0.50`).
- **R1 (`alpha` marginal mean across 4 arms in `BG128`):**
  - `FULL`: `a=0.02` (`gain +0.01811`, `ret 0.8733`, `sel 0.1195`) → `a=0.10` (`+0.01483`, `0.8556`, `0.3824`) → `a=0.50` (`+0.00609`, `0.7978`, `0.8638`).
  - `ENDPOINT`: `a=0.02` (`+0.01713`, `0.8713`, `0.1357`) → `a=0.10` (`+0.01464`, `0.8512`, `0.5487`) → `a=0.50` (`+0.00646`, `0.8130`, `0.9829`).
  - `RELATION`: `a=0.02` (`+0.01754`, `0.8761`, `0.1038`) → `a=0.10` (`+0.01487`, `0.8674`, `0.2303`) → `a=0.50` (`+0.01017`, `0.8408`, `0.6036`).
- **R3/R4 (`ENDPOINT` / `RELATION` vs `FULL` at `a=0.50`):** `RELATION` preserves substantially more mastered pairs (`0.8408` vs `0.7978`) and higher mean `p_yn_pair_gain` (`+0.01017` vs `+0.00609`) with near-orthogonal gradients (`cos ≈ -0.002` to `-0.039` vs `FULL`'s `-0.067`), while `ENDPOINT` hits `sel_acc = 0.9829` (`Y-MATCH-O 0.999`).
- **Matched `Y-MATCH-O − Y-MATCH-R` (`BG128`):**
  - `a=0.50`: **`FULL +0.01291 (5/5)`**, **`ENDPOINT +0.01233 (5/5)`**, **`RELATION +0.01198 (5/5)`** (reproducing A4-1C `BG64/FULL/0.50`: `+0.01005`, `4/5`).
  - `a=0.10`: `FULL +0.00257 (4/5)`, `ENDPOINT +0.00432 (3/5)`, `RELATION +0.00269 (4/5)`.
  - `a=0.02`: `FULL -0.00193 (1/5)`, `ENDPOINT +0.00047 (3/5)`, `RELATION -0.00093 (1/5)`.

## 4. Gradient/Displacement Diagnostics (`Y-MATCH-O`, `BG128`, `u0 → u80`)

- At `a=0.50`, `u0` weighted gradient ratio `(α||g_corr||)/((1−α)||g_bg||)` is **`1.834`** (`FULL`), **`1.926`** (`ENDPOINT`), and **`0.802`** (`RELATION`); at `a=0.02`, it drops to **`0.037 / 0.039 / 0.016`**.
- `FULL` shifts from `cos=+0.202` (`u0`) to `-0.065` (`u80`, `a=0.50`, `disp=4.4500`). `RELATION` stays nearly orthogonal throughout (`cos=-0.002` to `-0.039`, `disp=4.0445`).

## 5. Independent Verification & Resources

- **Zero-production-import NumPy forward verification:** **ALL `5 / 5` shards (`3,060 / 3,060` checkpoints)** verified with **`max_pair_acc_err = 0.00e+00`**, **`max_bidir_acc_err = 0.00e+00`**, **`max_u0_obj_err_np <= 1.34e-05`**. Exact gain-loss & exclusive/overlap identities vs initial and `REPLAY128` verified.
- **Global `validate_bundle` mutations:** **`9 / 9` exact intended rejections** ([A4_1D_VERIFY_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A4_1D_VERIFY_RECEIPT.json)).
- **Cleanup & retention:** `2,270` intermediate checkpoints deleted after exact shard verification; `460` retained weight files (`455` final `u160` + `5` `REPLAY64 u80`) + compact probe prediction `.npz` masks retained.
- **Resources:** **`685.64s` (`0.19 / 5.0` A6000 GPU-h)**; **`749.25s` CPU verify (`<1.0 / 50.0` CPU-core-h)**; **`12 GiB / 30 GiB` additional private storage**.
- **Discrepancies / Blockers:** None. All 5 SLURM jobs (`15598904`–`15598908`) exited `0:0` with empty stderr.

**STOP after A4-1D.**
