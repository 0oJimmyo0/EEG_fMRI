# A3-11B5A Report — GRID Full-Fit Provenance, Acquisition, and Construction Readiness

- **Stage:** `A3-11B5A` (branch `codex/acmmm-audit`, starting HEAD `c0fc5768d880aa0f02e8ff16206072d255efb136`, date `2026-12-29`)
- **Status:** **`A3_11B5A_COMPLETE_VERIFIED_STOP_AFTER_A3_11B5A`**
- **Scope:** Existing pilot replay (`B4-R` secondary calibration fix) + official GRID `20`-fit / `3`-dev acquisition, provenance mapping, nested inventory construction, and frozen feature extraction. All `10` evaluation media speakers (`s2, s3, s5, s9, s12, s14, s15, s23, s32, s33`) strictly sealed (`0` bytes accessed). `s21` excluded (missing video archive on Zenodo `3625687`). **No `20`-speaker classifier training or scoring performed.**

---

## 1. B4-R Secondary Calibration Correction (`A3_11B5A_B4R_CAL_FIX_RECEIPT.json`)

Fixed the `B4-R` secondary LOSO OOF scalar temperature mismatch by using:
- **Fold-local `B60`-subset standardization + PCA128** (fit on the `5` training speakers only = `400` recs; zero held-out speaker leakage)
- **Exact `complete_block` speaker-balanced sampling**: `12` complete blocks/speaker/update × `5` train speakers = `60` blocks × `32` rows = `1,920` rows/update (`160` updates, matched exposure)
- **Unavoidable 5-speaker vs 6-speaker difference:** each LOSO fold trains on `5` speakers (`400` blks / `12,800` rows) vs full `B480` fit (`6` speakers / `480` blks / `15,360` rows).
- Historical raw `B4-R` primary gates preserved unmodified (`col` PASS `3/3`, `cmd` FAIL `2/3`).

| Target | Mean `T` (new vs old) | Raw Dev `U` | Cal Dev `U` (new vs old) | Cal Dev `ECE-10` | Raw/Cal AUROC |
|---|---:|---:|---:|---:|---:|
| `cmd_mismatch` | `3.449` vs `3.558` | `-0.1159` | **`+0.2221`** vs `+0.2219` | `0.0368` | `0.8616 / 0.8616` |
| `col_mismatch` | `2.332` vs `2.402` | `+0.1142` | **`+0.3484`** vs `+0.3503` | `0.0525` | `0.9202 / 0.9202` |

Independent verifier re-solved all 10 per-target/per-seed temperatures (`max_temp_err = 5.25e-6`, `max_cal_u_err = 4.00e-9`).

---

## 2. Auto-AVSR Weight Licensing Audit

- **Code license:** Official `mpc001/auto_avsr` repository code is licensed under **Apache-2.0**.
- **Pre-trained weight license (`vsr_trlrs3_base.pth`):** Official README explicitly notes pre-trained weights *"may have their own licenses or terms and conditions derived from the dataset used for training"*. No standalone weight license file is shipped inside `auto_avsr`.
- **Dataset derivation (`LRS3`):** LRS3 derives from TED/TEDx videos (copyright remains with TED/TEDx creators; distribution mirrors commonly note CC BY 4.0 or research/academic terms).
- **Policy:** Restrict strictly to internal institutional academic research; report licensing uncertainty explicitly; **do not redistribute weights**.

---

## 3. Canonical Roles & Acquisition (`A3_11B5A_ACQUISITION_RECEIPT.json`)

- **Canonical MEDIA speaker roles (`A3_11B5A_FROZEN_PROTOCOL.json`):**
  - `fit_20` = previous `6` (`s1, s6, s7, s16, s17, s29`) + new `14` (`s4, s8, s10, s11, s19, s20, s22, s24, s25, s26, s27, s30, s31, s34`)
  - `dev_3` = `s13, s18, s28` (unchanged `18` dev blocks)
  - `sealed_eval_10` = `s2, s3, s5, s9, s12, s14, s15, s23, s32, s33` (**strictly absent on disk, manifests, and features**)
  - Excluded missing: `s21`
- **Acquisition:** `14/14` new fit video archives downloaded (`5.476 GiB` / `5,879,879,821 B`, all MD5-verified exact against Zenodo `3625687`). Selective HTTP Range audio extraction fetched **`1,013.1 MiB` (`1,062,293,035 B`)**, skipping `20,001` non-new/eval members (**zero eval bytes fetched**). Total new download **`6.4654 GiB`** (`<= 15 GiB` cap). All `14/14` new fit speakers have `1,000/1,000` paired video and audio files.

---

## 4. Complete 23-Speaker Media-to-Alignment Bijections (`A3_11B5A_MAPPING_23_RECEIPT.json`)

- Independently reconstructed all `23` (`20` fit + `3` dev) media→alignment bijections from complete `1,000/1,000` recording filename inventories against raw `alignments.zip`.
- **Critical provenance finding:** **`12 / 23` speakers were permuted** in Zenodo `3625687` `alignments.zip`:
  - `s6→s5`, `s10→s13`, `s11→s10`, `s13→s12`, `s18→s19`, `s19→s18`, `s20→s21`, `s22→s23`, `s26→s27`, `s27→s26`, `s28→s29`, `s29→s28`.
- **Lexical consistency:** all **`23,000 / 23,000`** 6-character utterance codes matched raw alignment words (`cmd/col/prep/let/dig/adv`).

---

## 5. Nested Inventories, `s8` Source Corruption Repair & Distinguishing Support (`A3_11B5A_INVENTORIES_RECEIPT.json`)

All nested inventories solved to HiGHS optimality with **exact `≤ 3/100` (`0.03`) 4-state categorical bounds** and **exact `ln(2)` additive convexity certificates** (`max_abs_grad_at_zero = 0.0`).

- **Official archive source-corruption discovery (`s8.zip`):** During Step 6 extraction, **`48` recordings failed with `Empty cropped video`**, all exclusively inside `s8`. Full file-size audit across all `23,000` `.mpg` files showed **`ONLY s8` contains truncated `<200 KB` `.mpg` files** (`105 / 1,000` inside MD5-verified official Zenodo `3625687` `s8.zip`: `5–11` readable frames vs `74` header frames, while `.wav` audio is normal `1.84–2.05 s`). All other `22` speakers have **`0`** files `<200 KB`.
- **Surgical repair (`a3_11b5a_fix_s8.py`):** Excluded all `105` `<200 KB` `s8` files (`50` had landed in `v1` `B1200`), preserved all `19` other fit speakers' blocks and all clean `s8` blocks untouched, and replaced only `40` dirty `s8` blocks (`B200: 9`, `B600: 14`, `B1200: 17`) in `5.3 s` total to produce `nested_inventories_20fit_v2.json`.

| Inventory | Blocks (`per spk`) | Unique Recs | Directed Rows | Exact `cmd`/`col` Incidence | Max `|dev|` (exact `≤ 3/100`) | Convexity `max |grad(0)|` |
|---|---:|---:|---:|---:|---:|---:|
| `B200` | `200` (`10`) | `1,600` | `6,400` | `100` each | `0.03000` (`PASS`) | `0.0` (`certified`) |
| `B600` | `600` (`30`) | `4,800` | `19,200` | `300` each | `0.03000` (`PASS`) | `0.0` (`certified`) |
| `B1200` | `1,200` (`60`) | `9,600` | `38,400` | `600` each | `0.02979` (`PASS`) | `0.0` (`certified`) |
| `k20` (indep.) | `20` (`1`) | `160` | `640` | `10` each | `0.02750` (`11/400`, `PASS`) | `0.0` (`certified`) |

`k200 = B200` and `k600 = B600` are both feasible at exact `≤ 3/100`.

---

## 6. Frozen Feature Extraction & Replay (`A3_11B5A_EXTRACT_RECEIPT.json`, `A3_11B5A_EXTRACT_REPLAY_RECEIPT.json`)

- **Fixed B3 representation (no reselection):**
  - Audio: `wav2vec2-base-960h`, `real_pre200ms`, exact `col_end` cutoff (zero future samples), `mean(L6..L9)`, `4bin` (`3072-d`), `sil`/`sp` excluded.
  - Video: `auto_avsr` `vsr_trlrs3_base.pth`, strict `[cmd_start, col_end]`, `window_margin=0`, zero right-pad, mean-pooled (`768-d`), `sil`/`sp` excluded.
- **Coverage (`b5a_all_features_private.npz`, `132.76 MiB`, SHA-256 `32a4f0ff...`):**
  - Total **`9,744 / 9,744`** (`9,600` fit + `144` unchanged dev): `2,026` reused from `B4`, `7,521` kept from `B5A v1`, `197` patched clean `s8`.
  - **`n_failures = 0`**, `nonfinite_audio = 0`, `nonfinite_video = 0`, `max_right_overshoot_ms = 0.0`.
  - Timing: `actual_pre200_ms_mean_v1 = 197.87 ms` (`min = 30.0 ms`), `patch mean/min = 200.0 ms`.
- **Cross-node replay (`12` recordings: `6` patched `s8` + `6` `extracted_b5a`):**
  - `n_failures = 0`, `max_abs_diff_audio = 1.965e-4`, `max_abs_diff_video = 1.624e-4` (cross-node FP32 tolerance `< 1e-3` between `gpu0301` extraction and `gpu0078` replay).

---

## 7. Independent Zero-Production-Import Verification (`A3_11B5A_VERIFY_RECEIPT.json`)

- **Status:** **`A3_11B5A_INDEPENDENT_VERIFICATION_PASS`** (`7/7` actual corruption injections rejected: swapped mapping, eval role leak, broken nesting, lexical label flip, nuisance violation, tampered temperature, large replay drift).
- Verified all `23/23` media→align bijections from raw `alignments.zip` + disk filenames, zero eval speaker presence, nested `B200 ⊂ B600 ⊂ B1200` exact `≤ 3/100` constraints, `b4r_cal_fix` OOF temperature re-solve (`max_temp_err = 5.25e-6`, `max_cal_u_err = 4.00e-9`), and feature cache SHA-256.

---

## 8. Resource Summary & Remaining Blockers

- **Downloads:** `6.4654 GiB` (`<= 15 GiB` cap).
- **Private storage (`paper_a-a3_11b5a`):** `18 GiB` (`<= 35 GiB` cap).
- **GPU:** `~0.44` A6000 GPU-hours (`28.56s` cal fix + `1,475.49s` v1 extract + `56.65s` patch extract/replay; `<= 12` GPU-h cap).
- **Remaining caveats/blockers before `20`-speaker training:**
  1. `auto_avsr` pre-trained weights have no standalone license file (derived from LRS3/TEDx); internal research only, no redistribution.
  2. Official Zenodo `3625687` `s8.zip` contains `105` truncated `<200 KB` `.mpg` files (already cleanly excluded in `v2` manifest).
  3. Cross-node A6000 FP32 replay tolerance is `~1.96e-4` (audio) / `~1.62e-4` (video).
- **Stop boundary:** **STOP after A3-11B5A.** No `20`-speaker classifier training, scoring, or evaluation media access performed.
