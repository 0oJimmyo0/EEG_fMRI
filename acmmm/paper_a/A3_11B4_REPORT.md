# A3-11B4 Report — Controlled Supervision Scaling & Fusion Accessibility

**Date:** 2026-12-29 · **Status:** `A3_11B4_B3_AUDIT_VERIFIED` / `A3_11B4_INVENTORIES_VERIFIED` / `A3_11B4_EXTRACT_VERIFIED` / `A3_11B4_TRAIN_COMPLETE` / `A3_11B4_VERIFY_VERIFIED`  
**Starting HEAD:** `3df0381e2817fbd80e0033ccd363796de5a607bb` (`codex/acmmm-audit`)  
**Scope:** Existing `6` fit + `3` dev speakers (`10` eval sealed), `5` seeds `[42,1027,3407,67,666]`, historical artifacts preserved unmodified. Zero downloads, installs, backbone training, or post-hoc tuning.

## 1. Independent B3 Audit & CTC Reporting Clarification
- **All `160/160` B3 LOSO configs recomputed** from `audio_crops_mean6_9_b3.npz` and raw `alignments.zip`: **`max_loso_acc_err = 0.0` exact**.
- **CTC reporting note:** B3 CTC `cmd_acc`/`col_acc` measured exact **token presence** in the normalized transcript (not strict positional slot accuracy).

## 2. Nested Fully Crossed Fit Inventories (`B60 ⊂ B120 ⊂ B240 ⊂ B480`)
Solved via sequential nested HiGHS binary MILP preserving the exact B3 `60`-block baseline and `18` unchanged dev blocks (`576` directed pairs):
- **`B60`:** `60` blks / `480` recs / `1,920` pairs / exact `max_dev = 7/240 (0.02917)` **`<= 0.03` PASS**.
- **`B120`:** `120` blks / `960` recs / `3,840` pairs / exact `max_dev = 7/240 (0.02917)` **`<= 0.03` PASS** (`1.66 s`).
- **`B240`:** `240` blks / `1,920` recs / `7,680` pairs / exact `max_dev = 143/4800 (0.02979)` **`<= 0.03` PASS** (`1.64 s`).
- **`B480`:** `480` blks / `3,840` recs / `15,360` pairs / exact `max_dev = 143/4800 (0.02979)` **`<= 0.03` PASS** (`63.34 s`).

## 3. Feature Extraction (`3,360` New + `624` Reused = `3,984/3,984`)
Fixed B3 representation (`real_pre200ms`, zero right-pad, `mean(L6..L9)`, `4bin` `3072-d` audio + strict `auto_avsr` `768-d` video; `sil`/`sp` excluded; verified media↔align bijection). **`0` failures**, `0` nonfinite, `right_overshoot_ms = 0.0`, `470.85 s` on 1× A6000. Extraction replay (12 new recs): **`max_diff_a = 0.0`, `max_diff_v = 0.0`**.

## 4. Primary Scaling Table — Schedule A (`160` Updates × `1,920` = `307,200` Pres/Run, Fixed B3 `PCA128`)

| Budget | Target | `FUSE2` AUROC (SD) | `ADD2` AUROC | `FUSE2−ADD2` | `FUSE2 U` | Train AUROC | Gap | Per-Spk (`s13/s18/s28`) | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `B60` | `cmd_mismatch` | `0.6949` (`0.0256`) | `0.5019` | `+0.1930` | `-0.8152` | `1.0000` | `+0.3051` | `0.691 / 0.640 / 0.753` | FAIL (2/3) |
| `B120` | `cmd_mismatch` | `0.7441` (`0.0185`) | `0.4975` | `+0.2465` | `-0.6158` | `1.0000` | `+0.2559` | `0.743 / 0.712 / 0.777` | FAIL (2/3) |
| `B240` | `cmd_mismatch` | `0.8196` (`0.0190`) | `0.4999` | `+0.3197` | `-0.3472` | `1.0000` | `+0.1804` | `0.808 / 0.820 / 0.831` | FAIL (2/3) |
| **`B480` *(PRIMARY)*** | **`cmd_mismatch`** | **`0.8592`** (`0.0073`) | `0.5002` | **`+0.3589`** | **`-0.1797`** | `1.0000` | `+0.1408` | **`0.835 / 0.858 / 0.885`** | **FAIL (2/3: `U < 0`)** |
| `B60` | `col_mismatch` | `0.8313` (`0.0229`) | `0.4973` | `+0.3340` | `-0.3005` | `1.0000` | `+0.1687` | `0.926 / 0.809 / 0.758` | FAIL (2/3) |
| `B120` | `col_mismatch` | `0.8921` (`0.0128`) | `0.4957` | `+0.3964` | `+0.0070` | `1.0000` | `+0.1079` | `0.981 / 0.860 / 0.835` | **PASS (3/3)** |
| `B240` | `col_mismatch` | `0.9142` (`0.0064`) | `0.4988` | `+0.4153` | `+0.1015` | `1.0000` | `+0.0858` | `0.991 / 0.868 / 0.884` | **PASS (3/3)** |
| **`B480` *(PRIMARY)*** | **`col_mismatch`** | **`0.9186`** (`0.0041`) | `0.5011` | **`+0.4175`** | **`+0.1049`** | `1.0000` | `+0.0814` | **`0.992 / 0.877 / 0.887`** | **`PASS (3/3)`** |

## 5. Secondary Scaling, Schedule B & Controls
- **Schedule A with refit fit-only `PCA128` (`B480`):** `cmd_mismatch` **`0.8659`** (`d=+0.3614`, `U=-0.1580`, FAIL 2/3); `col_mismatch` **`0.9288`** (`d=+0.4282`, **`U=+0.1853`**, **`PASS 3/3`**, `s13=0.998`).
- **Schedule B (fixed `20` epochs, `batch=1920`, fixed B3 `PCA128`):**
  - `cmd_mismatch`: `B60 (20 upd) 0.7074 (U=+0.0652)` → `B120 (40 upd) 0.7803 (U=+0.0999)` → `B240 (80 upd) 0.8284 (U=-0.0200)` → `B480 (160 upd) 0.8592 (U=-0.1797)`.
  - `col_mismatch`: `B60 0.8462 (U=+0.1925)` → `B120 0.9072 (U=+0.3039)` → `B240 0.9136 (U=+0.2040)` → `B480 0.9186 (U=+0.1049)` (**all 4 budgets PASS 3/3!**).
- **Crop isolation control (`B60`, `PCA128`, `Sched A`):** `strict_0ms → real_pre200ms` jumps `cmd` `0.5410 → 0.6949` (**`+0.1539`**) and `col` `0.7144 → 0.8313` (**`+0.1169`**).
- **B3 continuity replay (full-batch `20` ep on `B60`):** `cmd = 0.6848 (U=+0.0513)`, `col = 0.7310 (U=+0.0798)` — exact continuity.
- **B480 unimodal & shortcut controls:** `AUDIO_ONLY=0.5000`, `VIDEO_ONLY=0.5000`, `ADD2=0.5002/0.5011`; **zero flags** (`timing_only = 0.5198/0.5533`, `nuisance_only = 0.5314/0.5239`, all `< 0.60`).
- **Word probes & privileged `PM_mlp` (refit `PCA128`):** `B480 cmd` audio **`68.3%`**, video **`90.4%`**, `PM_mlp=0.8367`; `col` audio **`90.7%`**, video **`91.0%`**, `PM_mlp=0.9352`.

## 6. Independent Verification, Replay & Resources
- **`A3_11B4_VERIFY_VERIFIED`:** zero production imports, raw `alignments.zip` dev label reconstruction, exact nesting verified, **`max_metric_err = 0.0`**, extraction replay **`0.0/0.0`**, training replay **`0.0`** (`72` arrays), **`7/7` exact-reason corruption injections rejected**.
- **Resources:** `1 × A6000` (`~10.9 min` total, `<< 8 GPU-h`), CPU `< 0.2 core-h` (`<< 40`), additional private storage **`~71 MiB`** (`<< 8 GiB`).

## 7. Key Takeaways & Remaining Bottlenecks
- **Demonstrated:** **Both** representation (`real_pre200ms` `+0.154/+0.117` on `B60`) **and** supervision scaling (`B60→B480` **`+0.164 cmd / +0.087 col`** at fixed exposure) unlock clean cross-speaker multimodal interaction on GRID: **`col_mismatch` passes 3/3 primary gates (`0.9186`, `d=+0.4175`, `U=+0.1049`)** and **`cmd_mismatch` clears `0.8592` AUROC (`d=+0.3589`, all 3 dev speakers `0.835–0.885`)** with ZERO shortcut leakage.
- **Sole remaining gate miss (`cmd_mismatch` `U = -0.1797` under `160` updates):** pure **overconfidence/calibration** (`tr=1.0000`, `U` recovers monotonically `-0.815 → -0.616 → -0.347 → -0.180` with data; under `20–40` updates `cmd U` is already **`+0.065 to +0.100`**).
- **Remaining blockers before full cohort:** (1) Zenodo `3625687` speaker-label permutation audit across all `20 fit + 3 dev` speakers, (2) `auto_avsr` LRS3 weight terms check, (3) separate authorization for full `20`-fit-speaker acquisition and calibration/confirmatory stage.

**STOP after A3-11B4.** No full-cohort acquisition, confirmatory experiments, or post-hoc tuning.
