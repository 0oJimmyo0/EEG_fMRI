# A4-1E — Real VQA Corrective Coverage vs Repetition at Fixed Exposure

- **Status:** `A4_1E_RUN_COMPLETE` / `A4_1E_VERIFY_PASS`
- **Date:** 2026-12-31
- **Branch:** `codex/acmmm-audit` (starting HEAD `2f5116ab924558e5b4ad69f1637dd6703706c6ae`)
- **Pre-outcome freeze commit:** `e0e64c5f49d751082480180544c5dc48ba4546aa` (`sched_sha = cc21693fc2758571feefcb66ec2639fa08a6976e47c55b4f98b8baa4c16a03b6`).
- **Scope:** `B40` split seed `42`, seeds `[42, 1027, 3407, 67, 666]`, draws `[0, 1, 2]`, **`development` role UNOPENED/SEALED**. `Y-RANDOM` only, `BG128`, `FULL` loss, `k in [128, 256, 512, 1024]`, `alpha in [0.10, 0.50]`. `30` reused A4-1D `k128` runs + `5` reused `REPLAY128` controls + `90` new runs = **`125` runs / `750` checkpoint rows**.

## 1. Candidate-Only Feasibility & Reuse Provenance

- **Feasibility (`A4_1E_FEASIBILITY_TABLE.csv`):** **`5/5` seeds × `3` draws feasible** for exact image-disjoint nesting `k128 ⊂ k256 ⊂ k512 ⊂ k1024` (`2*k` unique images, zero replacement, zero relaxation): eligible pool `2,366–2,474` pairs spanning `3,995–4,136` unique images.
- **Reuse provenance & limitation disclosure:** A4-1D intermediate `k128` weights (`u10, u20, u40, u80`) were deleted after exact zero-import verification (`max_pair_acc_err = 0.00e+00`). A4-1E reuses verified A4-1D metrics and retained probe correctness masks for `u10–u80` (where `exposed_only == sel` identically since `320 >= 128` pairs are seen by `u10`), and **freshly verifies** `u0` (`MUL ep10`), all `30` retained `k128 u160` weights, all `30` `REPLAY128` checkpoints (`u0–u160`), and all `540` new checkpoints in pure NumPy.

## 2. `u80` Primary Results (Fixed Exposure: `2,560` Corrective Pairs + `10,240` BG Endpoints)

5-seed mean (draws averaged within seed first). Full tables: [A4_1E_RESULTS_ALL_750.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A4_1E_RESULTS_ALL_750.csv), [A4_1E_U80_SUMMARY.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A4_1E_U80_SUMMARY.csv), [A4_1E_CONTRASTS.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A4_1E_CONTRASTS.csv).

| Arm / `k` | `α` | `rep` | `sel` | `c128` | `p_yn_acc` | `p_yn_gain` | `Δ vs R128` | `vqa` | `bidir` | `R` | `\|B\|` | `ret` | `repR` | `+g/-l` | `repQ` | `unsQ` | `allG` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`REPLAY128`** | `0.00` | — | — | — | `0.37634` | `+0.01770` | `0.00000` | `0.7107` | `0.3811` | `1.152` | `1.782` | `0.8768` | `0.0964` | `70.6/50.4` | `+0.0219` | `+0.0151` | `+0.0127` |
| `k128` | `0.10` | `20.0` | `0.442` | `0.442` | `0.37143` | `+0.01280` | `-0.00491` | `0.7093` | `0.3760` | `1.129` | `1.748` | `0.8589` | `0.0987` | `72.3/57.7` | `+0.0142` | `+0.0119` | `+0.0096` |
| `k256` | `0.10` | `10.0` | `0.267` | `0.252` | `0.37622` | `+0.01759` | `-0.00012` | `0.7112` | `0.3805` | `1.127` | `1.738` | `0.8635` | `0.1036` | `75.9/55.8` | `+0.0216` | `+0.0151` | `+0.0121` |
| **`k512`** | `0.10` | `5.0` | `0.185` | `0.170` | **`0.37902`** | **`+0.02039`** | **`+0.00269`** | **`0.7115`** | **`0.3832`** | `1.127` | `1.730` | `0.8709` | `0.1039` | `76.1/52.8` | **`+0.0228`** | **`+0.0189`** | **`+0.0136`** |
| `k1024` | `0.10` | `2.5` | `0.147` | `0.138` | `0.37727` | `+0.01864` | `+0.00093` | `0.7108` | `0.3815` | `1.125` | `1.724` | `0.8685` | `0.1025` | `75.1/53.8` | `+0.0189` | `+0.0185` | `+0.0127` |
| `k128` | `0.50` | `20.0` | `0.904` | `0.904` | `0.36442` | `+0.00578` | `-0.01192` | `0.7044` | `0.3681` | `1.119` | `1.801` | `0.8096` | `0.1155` | `84.5/77.9` | `+0.0041` | `+0.0068` | `+0.0048` |
| `k256` | `0.50` | `10.0` | `0.742` | `0.740` | `0.36973` | `+0.01110` | `-0.00660` | `0.7075` | `0.3727` | `1.081` | `1.724` | `0.8109` | `0.1229` | `90.0/77.3` | `+0.0085` | `+0.0127` | `+0.0078` |
| `k512` | `0.50` | `5.0` | `0.459` | `0.443` | `0.37207` | `+0.01344` | `-0.00427` | `0.7090` | `0.3752` | `1.054` | `1.648` | `0.8280` | `0.1170` | `85.7/70.3` | `+0.0107` | `+0.0152` | `+0.0095` |
| `k1024` | `0.50` | `2.5` | `0.279` | `0.268` | `0.37090` | `+0.01227` | `-0.00543` | `0.7077` | `0.3739` | `1.028` | `1.591` | `0.8251` | `0.1167` | `85.5/71.5` | `+0.0073` | `+0.0154` | `+0.0089` |

## 3. Primary & Secondary Paired Seed Contrasts (`u80`, `p_yn_pair_acc`, tie tol `1e-12`)

- **Primary (`k1024 − k128`, `α=0.50`):** **`mean = +0.00649`** (`sd = 0.01030`, range `[-0.0096, +0.0175]`, **`4+ / 1− / 0=`**; seeds `[+0.0035, +0.0175, +0.0099, -0.0096, +0.0111]`).
  - Decomposition: `mastered_ret` **`+0.01554`** (`4+ / 1−`), `failure_repair_rate` `+0.00116` (`2+ / 3−`).
- **Secondary (`k1024 − k128`, `α=0.10`):** **`mean = +0.00584`** (`sd = 0.00566`, range `[-0.0029, +0.0105]`, **`4+ / 1− / 0=`**; `ret +0.00957`, `repR +0.00375`).
- **Adjacent coverage steps:**
  - `α=0.10`: `k256−k128 = +0.00479 (5+/0−)`, `k512−k256 = +0.00280 (5+/0−)`, `k1024−k512 = -0.00175 (1+/4−)`.
  - `α=0.50`: `k256−k128 = +0.00532 (4+/1−)`, `k512−k256 = +0.00234 (4+/1−)`, `k1024−k512 = -0.00117 (3+/2−)`.
- **Coverage-by-weight interaction `(k1024−k128|α=0.50) − (k1024−k128|α=0.10)`:** `+0.00064` (`sd = 0.01014`, `3+/2−`).
- **vs `REPLAY128` (`u80`):** At `α=0.10`, `k512 − REPLAY128 = +0.00269` (`3+/2−`, `[-0.0067, +0.0108]`), `k1024 − REPLAY128 = +0.00093` (`2+/3−`), `k256 − REPLAY128 = -0.00012` (`3+/2−`), `k128 − REPLAY128 = -0.00491` (`2+/3−`). At `α=0.50`, all four `k` are negative vs `REPLAY128` at `u80` (`-0.01192` to `-0.00427`).
- **Trajectory highlight (`u160`):** `REPLAY128 = +0.0167`; at `α=0.10`, `k512 = +0.0189` (`k1024 = +0.0164`); at `α=0.50`, `k512 = +0.0193` (`k1024 = +0.0159`).

## 4. Independent Verification, Cleanup & Resources

- **Standalone zero-import verifier (`a4_1e_verify.py`):** Verified **`540 / 540` new checkpoints** + **`30 / 30` `REPLAY128`** + **`30 / 30` retained `k128 u160`** via pure-NumPy forward pass (`max_pair_acc_err = 0.00e+00`, `max_bidir_acc_err = 0.00e+00`, `max_sel_acc_err = 0.00e+00`). Exact gain-loss identity checked on all `750` rows (`tol 1e-12`).
- **Single-entrypoint `validate_bundle` mutations:** **`9 / 9` exact intended rejections** ([A4_1E_VERIFY_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A4_1E_VERIFY_RECEIPT.json)).
- **Cleanup & retention:** `360` new intermediate checkpoints (`u0/u10/u20/u40`) deleted after exact verification; all `180` new `u80/u160` checkpoints + compact `.npz` replay evidence retained.
- **Resources:** SLURM `15602481` exited `0:0` (`00:04:54`, empty stderr); `118.14s` (**`0.03 / 2.0` A6000 GPU-h**); `164.91s` CPU verify (**`<0.2 / 30.0` CPU-core-h**); **`4.4 GiB / 20 GiB`** additional private storage.
- **Discrepancies / Blockers:** None.

**STOP after A4-1E.**
